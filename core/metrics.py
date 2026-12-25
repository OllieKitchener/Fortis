"""Built-in latency metrics for Fortis.

Every model call (chat, streaming chat, JSON analysis calls) is timed and counted, whole report runs and
triage runs are recorded as aggregate samples, and everything is kept in a rolling in-memory window and appended
to a JSON-lines file so the numbers survive restarts. This is what lets you compare configurations (CPU vs GPU,
context sizes, models) with measurements from the running program instead of guesses.

Definitions (all seconds unless noted):
  total_s            wall time of the call from entry until the last token
  queue_s            time spent before generation could start: model load + waiting for the model
  gen_s              time between acquiring the model and the last token
  ttft_s             time to the first token the MODEL produced (streaming calls; "prefill" latency)
  first_visible_s    time to the first token the USER could see (later than ttft_s for reasoning models,
                     whose thinking is filtered out)
  decode_tps         generated tokens per second after the first token (streaming calls only)
  tps                completion tokens / gen_s (includes prompt processing; every call)
  prefill_tps        prompt tokens / ttft_s (streaming calls only)
Token counts are exact when the backend reports them and tokenizer counts otherwise.
"""
import contextvars
import csv
import io
import json
import logging
import os
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from typing import Deque, Dict, Iterator, List, Optional

from .config import settings

logger = logging.getLogger(__name__)

MEMORY_WINDOW = 1000
MAX_FILE_BYTES = 2_000_000
_FILE = "latency.jsonl"


@dataclass
class Sample:
    ts: float
    kind: str                       # chat | stream | json | report | triage
    ok: bool = True
    error: str = ""
    model: str = ""
    backend: str = ""               # cpu | vulkan | hip | cuda | ...
    n_gpu_layers: int = 0
    n_ctx: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_s: float = 0.0
    queue_s: float = 0.0
    gen_s: float = 0.0
    ttft_s: Optional[float] = None
    first_visible_s: Optional[float] = None
    tps: Optional[float] = None
    decode_tps: Optional[float] = None
    prefill_tps: Optional[float] = None
    calls: int = 1                  # model calls represented by this sample (aggregates > 1)
    note: str = ""

    def finish(self) -> "Sample":
        if self.gen_s > 0 and self.completion_tokens > 0:
            self.tps = round(self.completion_tokens / self.gen_s, 2)
        if self.ttft_s and self.ttft_s > 0 and self.prompt_tokens:
            self.prefill_tps = round(self.prompt_tokens / self.ttft_s, 1)
        if self.ttft_s is not None and self.completion_tokens > 1 and self.gen_s > self.ttft_s:
            self.decode_tps = round((self.completion_tokens - 1) / (self.gen_s - self.ttft_s), 2)
        for name in ("total_s", "queue_s", "gen_s", "ttft_s", "first_visible_s"):
            v = getattr(self, name)
            if v is not None:
                setattr(self, name, round(v, 3))
        return self


_FIELD_NAMES = [f.name for f in fields(Sample)]


class _Scope:
    """Collects the calls made inside a `scope(...)` block (a whole report, a triage run)."""

    def __init__(self) -> None:
        self.samples: List[Sample] = []


_scope_var: "contextvars.ContextVar[Optional[_Scope]]" = contextvars.ContextVar("fortis_metrics_scope", default=None)


def _percentile(values: List[float], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round(p / 100.0 * (len(ordered) - 1)))))
    return round(ordered[k], 3)


def _mean(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 3) if values else None


class Recorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: Deque[Sample] = deque(maxlen=MEMORY_WINDOW)
        self._loaded_from: Optional[str] = None

    # ---- persistence -------------------------------------------------------
    def _path(self) -> str:
        return os.path.join(settings.metrics_dir, _FILE)

    def _ensure_loaded(self) -> None:
        path = self._path()
        if self._loaded_from == path:
            return
        self._samples.clear()
        self._loaded_from = path
        try:
            with open(path, encoding="utf-8") as f:
                for line in f.readlines()[-MEMORY_WINDOW:]:
                    try:
                        d = json.loads(line)
                        if not isinstance(d, dict):
                            continue
                        self._samples.append(Sample(**{k: v for k, v in d.items() if k in _FIELD_NAMES}))
                    except (ValueError, TypeError):
                        continue
        except OSError:
            pass

    def _append_file(self, sample: Sample) -> None:
        path = self._path()
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if os.path.exists(path) and os.path.getsize(path) > MAX_FILE_BYTES:
                os.replace(path, path + ".1")
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(sample)) + "\n")
        except OSError as e:
            logger.debug("could not persist latency sample: %s", e)

    # ---- recording ---------------------------------------------------------
    def add(self, sample: Sample) -> Sample:
        sample.finish()
        with self._lock:
            self._ensure_loaded()
            self._samples.append(sample)
            self._append_file(sample)
        scope = _scope_var.get()
        if scope is not None and sample.kind not in ("report", "triage"):
            scope.samples.append(sample)
        return sample

    def reset(self) -> None:
        with self._lock:
            self._ensure_loaded()
            self._samples.clear()
            try:
                os.remove(self._path())
            except OSError:
                pass

    # ---- reading -----------------------------------------------------------
    def recent(self, n: int = 20, kind: Optional[str] = None) -> List[Sample]:
        with self._lock:
            self._ensure_loaded()
            items = [s for s in self._samples if kind in (None, s.kind)]
        return items[-n:] if n > 0 else []          # items[-0:] would be the whole list

    def summary(self, kind: Optional[str] = None, last: int = 200) -> Dict[str, Dict]:
        """Per-kind statistics over the last *last* samples of each kind."""
        with self._lock:
            self._ensure_loaded()
            all_samples = list(self._samples)
        out: Dict[str, Dict] = {}
        for k in sorted({s.kind for s in all_samples}):
            if kind and k != kind:
                continue
            group = [s for s in all_samples if s.kind == k][-last:]
            ok = [s for s in group if s.ok]
            totals = [s.total_s for s in ok]
            out[k] = {
                "count": len(group), "errors": len(group) - len(ok),
                "total_s": {"mean": _mean(totals), "p50": _percentile(totals, 50), "p95": _percentile(totals, 95),
                            "max": round(max(totals), 3) if totals else None},
                "ttft_s_mean": _mean([s.ttft_s for s in ok if s.ttft_s is not None]),
                "first_visible_s_mean": _mean([s.first_visible_s for s in ok if s.first_visible_s is not None]),
                "queue_s_mean": _mean([s.queue_s for s in ok]),
                "tps_mean": _mean([s.tps for s in ok if s.tps]),
                "decode_tps_mean": _mean([s.decode_tps for s in ok if s.decode_tps]),
                "prefill_tps_mean": _mean([s.prefill_tps for s in ok if s.prefill_tps]),
                "prompt_tokens_mean": _mean([float(s.prompt_tokens) for s in ok if s.prompt_tokens]),
                "completion_tokens_mean": _mean([float(s.completion_tokens) for s in ok if s.completion_tokens]),
                "model_calls": sum(s.calls for s in group),
                "last_config": {"model": group[-1].model, "backend": group[-1].backend,
                                "n_gpu_layers": group[-1].n_gpu_layers, "n_ctx": group[-1].n_ctx},
            }
        return out

    def to_csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(_FIELD_NAMES)
        with self._lock:
            self._ensure_loaded()
            rows = list(self._samples)
        for s in rows:
            d = asdict(s)
            w.writerow([d[n] for n in _FIELD_NAMES])
        return buf.getvalue()


recorder = Recorder()


def record(kind: str, **fields_) -> Sample:
    return recorder.add(Sample(ts=time.time(), kind=kind, **fields_))


@contextmanager
def scope(kind: str, note: str = "") -> Iterator[_Scope]:
    """Time a whole operation (one report, one triage) and record it as a single aggregate sample made of
    every model call that happened inside the block."""
    sc = _Scope()
    token = _scope_var.set(sc)
    t0 = time.perf_counter()
    ok, err = True, ""
    try:
        yield sc
    except Exception as e:
        ok, err = False, str(e)[:160]
        raise
    finally:
        _scope_var.reset(token)
        calls = sc.samples
        agg = Sample(
            ts=time.time(), kind=kind, ok=ok, error=err, note=note,
            model=calls[-1].model if calls else "", backend=calls[-1].backend if calls else "",
            n_gpu_layers=calls[-1].n_gpu_layers if calls else 0, n_ctx=calls[-1].n_ctx if calls else 0,
            prompt_tokens=sum(c.prompt_tokens for c in calls), completion_tokens=sum(c.completion_tokens for c in calls),
            total_s=time.perf_counter() - t0, queue_s=sum(c.queue_s for c in calls),
            gen_s=sum(c.gen_s for c in calls), calls=len(calls),
        )
        recorder.add(agg)
        sc.aggregate = agg  # type: ignore[attr-defined]


def describe(sample: Sample) -> str:
    """One short human line, e.g. 'Generated in 42.1 s (7 model calls, 31.2 tok/s)'."""
    bits = []
    if sample.calls > 1:
        bits.append(f"{sample.calls} model calls")
    if sample.completion_tokens:
        bits.append(f"{sample.completion_tokens} tokens")
    if sample.tps:
        bits.append(f"{sample.tps:g} tok/s")
    tail = f" ({', '.join(bits)})" if bits else ""
    return f"{sample.total_s:.1f} s{tail}"
