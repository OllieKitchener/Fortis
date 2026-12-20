"""
Real inference backend: llama-cpp-python on a local Qwen3.5 GGUF.

Loaded lazily — importing this module does not import llama_cpp or load
weights. The model loads on first chat call (or explicitly via load_model
from the desktop launcher / model manager), inside a lock, with a warm-up
generation so the first user message doesn't absorb load time.

Uses create_chat_completion (not raw prompt strings) so the model's chat
template is applied by llama.cpp; Qwen3.5 emits clean content without
reasoning tags at these temperatures.
"""
import asyncio
import json
import logging
import os
import threading
import time
from typing import List, Dict, Optional

from core.config import settings
from core.errors import GenerationTruncated

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()  # one generation at a time per llama context
_LOCK_WAIT_S = 120  # max wait for a previous generation before failing loudly
_BUSY_MSG = (
    "The model is still busy with a previous request. Wait for it to finish "
    "or restart Fortis if it never does."
)
_STATE: dict = {
    "model": None, "path": None, "error": None, "loading": False,
    "offload_level": None,
}

_STOP_TOKENS = ["<|im_end|>"]  # NOT </think>: that would end reasoning models before the answer


def current_model_path() -> Optional[str]:
    """Path of the model that should be used, or None if none is available.
    Priority: FORTIS_MODEL_PATH env var, then the model manager's selection,
    then the newest GGUF in the models dir."""
    env = os.getenv("FORTIS_MODEL_PATH")
    if env and os.path.isfile(env):
        return env
    try:
        from engine.model_manager import current_selection
        selected = current_selection()
        if selected and os.path.isfile(selected):
            return selected
    except Exception:
        logger.debug("Could not read persisted model selection", exc_info=True)
    try:
        ggufs = [
            f for f in os.listdir(settings.models_dir) if f.lower().endswith(".gguf")
        ]
        if ggufs:
            newest = max(
                ggufs,
                key=lambda f: os.path.getmtime(os.path.join(settings.models_dir, f)),
            )
            return os.path.join(settings.models_dir, newest)
    except OSError:
        pass
    return None


def model_status() -> Optional[str]:
    """None if a model is loaded or loadable, else a human-readable warning."""
    if _STATE["model"] is not None:
        return None
    if _STATE["error"]:
        return f"Model failed to load: {_STATE['error']}"
    if current_model_path() is None:
        return (
            "No model file found. Use the model picker in the app to download "
            "a Qwen3.5 GGUF (tiers: 0.8B / 2B / 4B / 9B), or set FORTIS_MODEL_PATH."
        )
    return None  # loadable on demand


def _backend_wheel() -> str:
    """Which llama-cpp wheel flavor is usable: "cuda" when the verified CUDA
    marker exists and llama_cpp imports, "vulkan"/"hip" for an AMD-capable
    build, "cpu" when llama_cpp imports with no GPU backend, "none" when
    there is no llama_cpp at all."""
    try:
        import llama_cpp  # noqa: F401
    except Exception:
        return "none"
    try:
        from engine.hardware import cuda_marker_exists, llama_gpu_backend
        backend = llama_gpu_backend()
        if backend in ("vulkan", "hip"):
            return backend  # real capability beats a stale CUDA marker file
        if cuda_marker_exists():
            return "cuda"
        return "cuda" if backend == "cuda" else "cpu"
    except Exception:
        return "cpu"


def hardware_status(hw: Optional["Hardware"] = None) -> Dict[str, object]:
    """Hardware/offload snapshot for /api/model/status. `offload` is
    "unknown" before the first load; a zero layer count is reported as "cpu"
    even when CUDA is available so the UI can warn about failed offload."""
    if hw is None:
        try:
            from engine.hardware import detect
            hw = detect()
        except Exception:
            hw = None
    level = _STATE.get("offload_level")
    if level is None:
        offload = "unknown"
    elif level >= 999:
        offload = "full"
    elif level > 0:
        offload = "partial"
    else:
        offload = "cpu"
    return {
        "vram_gb": round(getattr(hw, "vram_gb", 0.0), 1),
        "ram_gb": round(getattr(hw, "ram_gb", 0.0), 1),
        "has_nvidia": bool(getattr(hw, "has_nvidia", False)),
        "has_amd": bool(getattr(hw, "has_amd", False)),
        "gpu_name": getattr(hw, "gpu_name", "") or "",
        "offload": offload,
        "offload_layers": level,
        "backend_wheel": _backend_wheel(),
    }


def _auto_gpu_layers(path: Optional[str] = None) -> int:
    """Chooses n_gpu_layers when settings.n_gpu_layers is -1 (auto).

    An explicit value >= 0 is passed through verbatim. With a usable CUDA
    or AMD (Vulkan/HIP) build, full offload (999) requires free VRAM to cover the model file plus
    an estimated KV cache of kv_gb = (n_ctx / 8192) * model_gb * 0.35 with a
    0.5 GB safety margin; otherwise a proportional layer count
    max(1, int(999 * free_vram / (model_gb + kv_gb))) clamped to 95% is used
    (llama.cpp scales its numeric layer parameter against the true layer
    count, so a fraction of 999 offloads roughly that fraction of layers).
    Without a GPU backend this is always 0.
    """
    try:
        if settings.n_gpu_layers >= 0:
            return settings.n_gpu_layers
        from engine.hardware import can_use_gpu, gpu_free_vram_gb
        if not can_use_gpu():
            return 0
        if path is None:
            path = current_model_path()
        model_gb = _model_size_gb(path)
        kv_gb = (settings.n_ctx / 8192.0) * model_gb * 0.35
        need_gb = model_gb + kv_gb
        free_gb = gpu_free_vram_gb()
        if free_gb >= need_gb + 0.5:
            return 999
        fraction = max(0.0, min(0.95, free_gb / need_gb if need_gb > 0 else 0.0))
        return max(1, int(999 * fraction))
    except Exception:
        return 0


_CTX_STEPS = (8192, 12288, 16384, 24576, 32768, 49152, 65536)
_CTX_BASE: dict = {}  # model path -> the tier/default context it started from


def _auto_n_ctx(path: Optional[str]) -> int:
    """Context window for this load.

    Never below the tier default. An explicit FORTIS_N_CTX always wins. With a
    usable GPU the window grows to the largest step whose weights + KV cache
    fit the VRAM budget, so a bigger card buys room for longer reports.
    """
    base = _CTX_BASE.setdefault(path, settings.n_ctx)
    env = os.getenv("FORTIS_N_CTX")
    if env:
        try:
            return max(512, int(env))
        except ValueError:
            pass
    if settings.n_gpu_layers == 0:
        return base
    try:
        from engine.hardware import can_use_gpu, gpu_free_vram_gb
        if not can_use_gpu():
            return base
        free = gpu_free_vram_gb()
        budget = min(settings.vram_budget_gb, free) if settings.vram_budget_gb > 0 else free * 0.95
        model_gb = _model_size_gb(path)
        if model_gb <= 0:
            return base
        best = base
        for ctx in _CTX_STEPS:
            if ctx > settings.n_ctx_max:
                break
            need = model_gb * 1.1 + (ctx / 8192.0) * model_gb * 0.35
            if need <= budget:
                best = max(best, ctx)
        return best
    except Exception:
        return base


def _model_size_gb(path: Optional[str]) -> float:
    """GGUF size in GiB; 0.0 when the file is missing/unreadable."""
    if not path:
        return 0.0
    try:
        return os.path.getsize(path) / (1024 ** 3)
    except OSError:
        return 0.0


def _resolved_threads() -> int:
    """Worker thread count for llama.cpp: settings.n_threads when set > 0,
    else the hyperthread-adjusted physical core estimate."""
    if settings.n_threads > 0:
        return settings.n_threads
    try:
        from engine.hardware import physical_core_estimate
        return physical_core_estimate()
    except Exception:
        logical = os.cpu_count() or 2
        return max(1, logical // 2 if logical >= 16 else logical)


def _oom_ladder(attempted: int) -> List[int]:
    """Fallback n_gpu_layers attempts after `attempted` fails: ~75%, ~50%,
    then CPU-only. Empty when the first attempt is already CPU."""
    if attempted <= 0:
        return []
    steps = []
    prev = attempted
    for frac in (0.75, 0.5, 0.0):
        nxt = int(attempted * frac)
        if nxt < prev:
            steps.append(nxt)
            prev = nxt
    return steps


def _load_sync() -> None:
    """Blocking load. Caller must hold _LOCK."""
    path = current_model_path()
    if path is None:
        _STATE["error"] = "no model file available"
        return
    if _STATE["model"] is not None and _STATE["path"] == path:
        return  # already loaded
    try:
        if settings.vk_device and "GGML_VK_VISIBLE_DEVICES" not in os.environ:
            # must be set before llama.cpp initialises its backends
            os.environ["GGML_VK_VISIBLE_DEVICES"] = settings.vk_device
        from llama_cpp import Llama

        n_threads = _resolved_threads()
        base_ctx = _CTX_BASE.setdefault(path, settings.n_ctx)
        grown_ctx = _auto_n_ctx(path)
        settings.n_ctx = grown_ctx          # everything that budgets prompts reads this
        known = _STATE.get("offload_level")
        if known is not None:
            first = known
        else:
            first = settings.n_gpu_layers
            if first == -1:
                first = _auto_gpu_layers(path)
        # (gpu layers, context). A grown context that does not fit is dropped
        # back to the tier default before GPU layers are given up.
        attempts = [(first, grown_ctx)]
        if grown_ctx > base_ctx:
            attempts.append((first, base_ctx))
        attempts += [(n, base_ctx) for n in _oom_ladder(first)]

        llm = None
        last_error: Optional[Exception] = None
        for i, (n_gpu, ctx) in enumerate(attempts):
            if i > 0:
                logger.warning(
                    "GPU load failed at n_gpu_layers=%d n_ctx=%d (%s); retrying with n_gpu_layers=%d n_ctx=%d",
                    attempts[i - 1][0], attempts[i - 1][1], last_error, n_gpu, ctx,
                )
            settings.n_ctx = ctx
            logger.info(
                "Loading GGUF: %s (n_gpu_layers=%s, n_ctx=%d, n_threads=%d, n_batch=%d)",
                os.path.basename(path), n_gpu, ctx, n_threads, settings.n_batch,
            )
            t0 = time.time()
            try:
                kwargs = dict(
                    model_path=path,
                    n_ctx=ctx,
                    n_gpu_layers=n_gpu,
                    n_threads=n_threads,
                    n_batch=settings.n_batch,
                    verbose=False,
                )
                if settings.flash_attn and n_gpu > 0:
                    kwargs["flash_attn"] = True
                llm = Llama(**kwargs)
                break
            except Exception as e:
                last_error = e
                llm = None
                if n_gpu <= 0 or not (_is_cuda_oom_error(e) or _is_generic_load_failure(e)):
                    raise
        if llm is None:
            if last_error is not None:
                raise last_error
            raise RuntimeError("model load failed")
        # warm-up so the first real message is not the compile/load hit
        try:
            llm.create_chat_completion(
                messages=[{"role": "user", "content": "OK"}],
                max_tokens=1, temperature=0.0,
            )
        except Exception:
            pass
        _STATE["think_template"], _STATE["think_toggle"] = _template_flags(llm)
        _STATE["model"] = llm
        _STATE["path"] = path
        _STATE["error"] = None
        _STATE["offload_level"] = n_gpu
        logger.info("Model ready in %.1fs (n_gpu_layers=%d, n_ctx=%d)", time.time() - t0, n_gpu, settings.n_ctx)
    except Exception as e:
        _STATE["model"] = None
        _STATE["path"] = None
        _STATE["error"] = str(e)
        _STATE["offload_level"] = None
        logger.exception("Failed to load model %s", path)
        raise


def load_model(path: Optional[str] = None, n_ctx: Optional[int] = None) -> None:
    """Explicit load (model switch in the UI). Raises on failure."""
    if path:
        os.environ["FORTIS_MODEL_PATH"] = path
    if n_ctx:
        settings.n_ctx = n_ctx
    with _LOCK:
        _STATE["model"] = None
        _STATE["path"] = None
        _STATE["error"] = None
        _load_sync()


def ensure_loaded() -> None:
    with _LOCK:
        if _STATE["model"] is None:
            _load_sync()


def _clean(text: str) -> str:
    """Removes reasoning from a finished completion. Reasoning models write
    their thinking first and the answer after </think>; when the reply is cut
    off while still thinking there is no answer, so the result is empty."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    elif text.lstrip().startswith("<think>"):
        return ""
    return text.strip()


def _friendly_engine_error(e: Exception) -> Exception:
    """llama.cpp reports a too-long prompt as a bare ValueError; say what it means."""
    if "exceed context window" in str(e).lower():
        return RuntimeError(
            f"The request is larger than the model's context window ({settings.n_ctx} tokens). "
            "Use a smaller document, or raise FORTIS_N_CTX (needs more RAM/VRAM)."
        )
    return e


NO_ANSWER_MSG = (
    "The model spent its whole token budget thinking and gave no answer. "
    "Try again, ask a narrower question, or pick a non-reasoning model in Model."
)


class _ThinkFilter:
    """Streaming filter that removes reasoning from a token stream.

    States: start (probing the first characters), wait (model is known to
    reason but its <think> was opened by the chat template, so the output is
    reasoning up to </think> with no opening tag), think (explicit <think>
    seen), answer (pass-through). Handles tags split across chunks."""
    OPEN, CLOSE, PROBE = "<think>", "</think>", 32

    def __init__(self, assume_reasoning: bool = False):
        self.state = "wait" if assume_reasoning else "start"
        self.buf = ""
        self.strip_lead = False  # drop blank lines that follow </think>

    def feed(self, piece: str) -> str:
        self.buf += piece
        while True:
            if self.state in ("start", "wait"):
                s = self.buf.lstrip()
                if s.startswith(self.OPEN):
                    self.buf = s[len(self.OPEN):]
                    self.state = "think"
                    continue
                i = self.buf.find(self.CLOSE)
                if i != -1:
                    self.buf = self.buf[i + len(self.CLOSE):]
                    self.state = "answer"
                    self.strip_lead = True
                    continue
                if self.state == "wait":
                    return ""
                if self.OPEN.startswith(s) and len(s) < len(self.OPEN):
                    return ""  # could still become "<think>"
                if len(self.buf) < self.PROBE:
                    return ""
                self.state = "answer"
                continue
            if self.state == "think":
                i = self.buf.find(self.CLOSE)
                if i == -1:
                    self.buf = self.buf[-(len(self.CLOSE) - 1):]  # keep a possible split tag
                    return ""
                self.buf = self.buf[i + len(self.CLOSE):]
                self.state = "answer"
                self.strip_lead = True
                continue
            out, self.buf = self.buf, ""
            if self.CLOSE in out:
                out = out.split(self.CLOSE)[-1]
            if self.strip_lead:
                out = out.lstrip()
                if out:
                    self.strip_lead = False
            return out

    def finish(self) -> str:
        if self.state == "think":
            return NO_ANSWER_MSG          # ran out of tokens while still reasoning
        if self.state in ("start", "wait"):
            out, self.buf = self.buf, ""  # no tags at all: it was a direct answer
            return out
        return ""


def _template_flags(llm) -> tuple:
    """(template mentions <think>, template has an enable_thinking switch)."""
    try:
        tpl = (getattr(llm, "metadata", None) or {}).get("tokenizer.chat_template", "") or ""
    except Exception:
        tpl = ""
    return ("<think>" in tpl, "enable_thinking" in tpl)


def _assume_reasoning() -> bool:
    """True when the loaded model will emit reasoning we must filter out."""
    if not _STATE.get("think_template"):
        return False
    if _STATE.get("think_toggle") and not settings.thinking:
        return False  # we switch thinking off via the template
    return True


def _generation_limit(messages, base: int) -> int:
    """Reasoning models spend tokens thinking, so give them extra headroom,
    but never more than the context window can hold."""
    if not _assume_reasoning():
        return base
    est_prompt = sum(len(m.get("content", "")) for m in messages) // 3 + 64
    return max(256, max(base, min(2 * base, settings.n_ctx - est_prompt - 128)))


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = [l for l in text.splitlines() if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start:end + 1]
    return text


def _handler_for(llm):
    from llama_cpp import llama_chat_format
    return (
        getattr(llm, "chat_handler", None)
        or getattr(llm, "_chat_handlers", {}).get(getattr(llm, "chat_format", None))
        or llama_chat_format.get_chat_completion_handler(llm.chat_format)
    )


def _complete(llm, messages, temperature, max_tokens, stream=False, json_mode=False):
    kw = dict(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stop=_STOP_TOKENS,
        stream=stream,
    )
    if json_mode and settings.json_grammar:
        kw["response_format"] = {"type": "json_object"}
    try:
        if _STATE.get("think_toggle"):
            # create_chat_completion cannot forward template variables, the
            # chat handler can: this switches Qwen3.x thinking on/off.
            return _handler_for(llm)(llama=llm, enable_thinking=settings.thinking, **kw)
        return llm.create_chat_completion(**kw)
    except Exception:
        if "response_format" in kw:
            kw.pop("response_format")  # grammar unsupported here: free-form JSON
            return llm.create_chat_completion(**kw)
        if _STATE.get("think_toggle"):
            return llm.create_chat_completion(**kw)  # handler route unavailable
        raise


async def chat(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    json_mode: bool = False,
    max_tokens: int | None = None,
) -> str:
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, ensure_loaded)  # never block the event loop
    llm = _STATE["model"]
    # Resolve the default outside the executor closure: assigning to
    # max_tokens inside run() would make it a closure-local name and the
    # first read would raise UnboundLocalError.
    limit = _generation_limit(messages, max_tokens if max_tokens is not None else (3072 if json_mode else 2048))
    # never ask for more reply tokens than the window can hold next to the prompt
    est_prompt = sum(len(m.get("content", "")) for m in messages) // 3 + 64
    limit = min(limit, max(64, settings.n_ctx - est_prompt - 32))  # only ever lowers a request

    def run() -> str:
        if not _INFER_LOCK.acquire(timeout=_LOCK_WAIT_S):
            raise RuntimeError(_BUSY_MSG)
        try:
            out = _complete(llm, messages, temperature, limit, json_mode=json_mode)
        except ValueError as ve:
            raise _friendly_engine_error(ve) from ve
        finally:
            _INFER_LOCK.release()
        choice = out["choices"][0]
        raw = choice["message"].get("content", "") or ""
        content = _clean(raw)
        if json_mode and choice.get("finish_reason") == "length":
            raise GenerationTruncated(content, limit)
        if raw.strip() and not content:
            raise RuntimeError(NO_ANSWER_MSG)
        if json_mode:
            content = _extract_json_text(content)
        return content

    return await loop.run_in_executor(None, run)


async def chat_stream(
    messages: List[Dict[str, str]], temperature: float = 0.2
):
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, ensure_loaded)  # never block the event loop
    llm = _STATE["model"]
    queue: asyncio.Queue = asyncio.Queue()
    cancel = threading.Event()  # set when the consumer goes away

    limit = _generation_limit(messages, 2048)

    def run():
        if not _INFER_LOCK.acquire(timeout=_LOCK_WAIT_S):
            loop.call_soon_threadsafe(queue.put_nowait, ("error", _BUSY_MSG))
            return
        try:
            stream = _complete(llm, messages, temperature, limit, stream=True)
            filt = _ThinkFilter(assume_reasoning=_assume_reasoning())
            for part in stream:
                if cancel.is_set():
                    break  # client disconnected: free the model for the next request
                delta = part["choices"][0].get("delta", {})
                piece = filt.feed(delta.get("content") or "")
                if piece:
                    loop.call_soon_threadsafe(queue.put_nowait, ("t", piece))
            if not cancel.is_set():
                tail = filt.finish()
                if tail:
                    loop.call_soon_threadsafe(queue.put_nowait, ("t", tail))
            loop.call_soon_threadsafe(queue.put_nowait, ("done", ""))
        except Exception as e:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(_friendly_engine_error(e))))
        finally:
            _INFER_LOCK.release()

    threading.Thread(target=run, daemon=True).start()
    try:
        while True:
            kind, payload = await queue.get()
            if kind == "t":
                yield payload
            elif kind == "error":
                raise RuntimeError(payload)
            else:
                break
    finally:
        cancel.set()


def _is_cuda_oom_error(e: Exception) -> bool:
    text = str(e).lower()
    return any(
        k in text
        for k in (
            "out of memory",
            "cuda_error",
            "cudaerror",
            "failed to allocate",
            "ggml_backend_cuda_buffer",
            # Vulkan / HIP (AMD) equivalents
            "out of device memory",
            "outofdevicememory",
            "vk::",
            "hiperror",
            "hipmalloc",
            "ggml_backend_vk_buffer",
            "unable to allocate",
        )
    )


def _is_generic_load_failure(e: Exception) -> bool:
    """With verbose=False llama.cpp often reports a GPU out-of-memory only as
    a bare "Failed to load model from file"; with GPU layers requested that is
    worth retrying with fewer layers before giving up."""
    return "failed to load model" in str(e).lower()


def unload() -> None:
    with _LOCK:
        _STATE["model"] = None
        _STATE["path"] = None
        _STATE["error"] = None
        _STATE["offload_level"] = None
        _STATE["think_template"] = False
        _STATE["think_toggle"] = False
