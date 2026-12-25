import os
import sys

_ALLOWED_ENV_KEYS = frozenset(
    {
        "EMBEDDING_BACKEND", "EMBEDDING_MODEL", "MAX_CONTEXT_TOKENS",
        "CHUNK_SIZE_TOKENS", "CHUNK_OVERLAP_TOKENS", "TOP_K_USER_DOC",
        "TOP_K_FRAMEWORK", "HIERARCHICAL_THRESHOLD_TOKENS", "MAP_BATCH_TOKENS",
        "RAG_LEVEL", "RERANK_MODEL", "RERANK_BACKEND", "RERANK_CANDIDATE_MULTIPLIER",
        "RERANK_MIN_RAM_GB", "BM25_RRF_K", "UPLOAD_DIR", "REPORT_DIR",
        "CHROMA_PERSIST_DIR", "DB_PATH",
    }
)


def _is_allowed_env_key(key: str) -> bool:
    return key.startswith("FORTIS_") or key in _ALLOWED_ENV_KEYS


def _load_env_file() -> None:
    """Minimal .env loader so documented env overrides actually take effect;
    real environment variables always win. Only simple KEY=VALUE lines are
    parsed; existing values are never replaced."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip().strip('"').strip("'")
                if key and key not in os.environ and _is_allowed_env_key(key):
                    os.environ.setdefault(key, value)
    except (OSError, UnicodeDecodeError, ValueError):
        pass


_load_env_file()


def _env_int(name: str, default: str) -> int:
    """int(os.getenv(...)) with graceful fallback; a malformed value must not
    kill the app at import time."""
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return int(default)


def _env_float(name: str, default: str) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return float(default)


# Data root: everything persistent (Chroma, SQLite, uploads, reports, models)
# lives under one directory. Override with FORTIS_DATA_DIR.
def _default_data_dir() -> str:
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
        return os.path.join(base, "Fortis")
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "Fortis")


DATA_DIR = os.getenv("FORTIS_DATA_DIR", _default_data_dir())


class Settings:
    # ---- Engine (llama.cpp) ----
    # Models are GGUF files managed by engine/model_manager.py, stored under
    # DATA_DIR/models. OLLAMA_* env vars are no longer used.
    models_dir: str = os.getenv("FORTIS_MODELS_DIR", os.path.join(DATA_DIR, "models"))
    default_model_tier: str = os.getenv("FORTIS_MODEL_TIER", "auto")
    n_ctx: int = _env_int("FORTIS_N_CTX", "8192")
    n_gpu_layers: int = _env_int("FORTIS_N_GPU_LAYERS", "-1")  # -1 = engine decides
    # CPU inference tuning. -1 = auto (physical core count, hyperthreads
    # excluded). Hyperthreads hurt llama.cpp throughput; default sizing
    # assumes ~2 physical cores per 4 logical ones on desktop parts.
    n_threads: int = _env_int("FORTIS_N_THREADS", "-1")
    n_batch: int = _env_int("FORTIS_N_BATCH", "512")
    # Vulkan (AMD/Intel) only: index of the GPU to use, as listed by
    # `vulkaninfo --summary`. Empty = let llama.cpp choose (discrete first).
    vk_device: str = os.getenv("FORTIS_VK_DEVICE", "")
    # Threat-intelligence enrichment (core/intel). KEV is a public catalogue
    # downloaded without sending any user data; NVD lookups send CVE IDs to
    # nvd.nist.gov, so they are off by default (Fortis is local-first).
    intel_enabled: bool = os.getenv("FORTIS_INTEL_ENABLED", "1") == "1"
    intel_online: bool = os.getenv("FORTIS_INTEL_ONLINE", "1") == "1"
    kev_url: str = os.getenv(
        "FORTIS_KEV_URL",
        "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json",
    )
    kev_ttl_hours: int = _env_int("FORTIS_KEV_TTL_HOURS", "24")
    nvd_lookup: bool = os.getenv("FORTIS_NVD_LOOKUP", "0") == "1"
    nvd_api_key: str = os.getenv("NVD_API_KEY", "")
    intel_dir: str = os.path.join(DATA_DIR, "intel")
    metrics_dir: str = os.path.join(DATA_DIR, "metrics")
    diagnostics_dir: str = os.path.join(DATA_DIR, "diagnostics")
    # Keep the llama.cpp prompt/KV cache between chat requests (faster follow-ups, but it is stale-state risk).
    # Default off: every request starts from a clean context. JSON/analysis calls ALWAYS start clean.
    prompt_cache: bool = os.getenv("FORTIS_PROMPT_CACHE", "0") == "1"
    # SOC alert-triage agent (core/agent). The deterministic verdict always runs;
    # the model step only refines it and is bounded by guardrails.
    agent_enabled: bool = os.getenv("FORTIS_AGENT_ENABLED", "1") == "1"
    agent_llm: bool = os.getenv("FORTIS_AGENT_LLM", "1") == "1"
    agent_llm_timeout: int = _env_int("FORTIS_AGENT_LLM_TIMEOUT", "120")
    # How much VRAM Fortis may plan around when it sizes the context window.
    # 0 = auto (use the free VRAM). With a GPU build, a bigger budget means a
    # bigger context window, which means room for longer reports.
    vram_budget_gb: float = float(os.getenv("FORTIS_VRAM_BUDGET_GB", "0") or 0)
    # Upper bound for the automatic context size (models are trained for 32k+;
    # going beyond that costs quality and memory for little gain).
    n_ctx_max: int = _env_int("FORTIS_N_CTX_MAX", "32768")
    # Reply budget for report/analysis JSON. 0 = auto (grows with the context).
    report_max_tokens: int = _env_int("FORTIS_REPORT_MAX_TOKENS", "0")
    # Reasoning ("thinking") models. Off by default: thinking burns the token
    # budget, slows answers and broke JSON reports. Only affects models whose
    # chat template has an enable_thinking switch (Qwen3.x); models that always
    # think (DeepSeek-R1 distills) have their reasoning filtered out instead.
    thinking: bool = os.getenv("FORTIS_THINKING", "0") == "1"
    # Constrain report/analysis JSON output with a JSON grammar so it cannot
    # come back malformed. Falls back to free-form output if unsupported.
    json_grammar: bool = os.getenv("FORTIS_JSON_GRAMMAR", "1") == "1"
    # Flash attention cuts KV-cache memory and speeds long prompts on GPU.
    # Off by default because support varies by driver/backend.
    flash_attn: bool = os.getenv("FORTIS_FLASH_ATTN", "0") == "1"
    # When true, the report pipeline sizes map batches for slow backends
    # (fewer, larger LLM calls) and the UI surfaces a progress endpoint.
    # Kept as one switch so stub/test runs exercise the same code paths.
    engine_slow_backend: bool = os.getenv("FORTIS_SLOW_BACKEND", "0") == "1"

    # ---- Embeddings ----
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    # ---- Storage ----
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", os.path.join(DATA_DIR, "chroma"))
    upload_dir: str = os.getenv("UPLOAD_DIR", os.path.join(DATA_DIR, "uploads"))
    report_dir: str = os.getenv("REPORT_DIR", os.path.join(DATA_DIR, "reports"))
    db_path: str = os.getenv("DB_PATH", os.path.join(DATA_DIR, "engagements.sqlite3"))

    # ---- RAG budgets ----
    max_context_tokens: int = _env_int("MAX_CONTEXT_TOKENS", "6000")
    chunk_size_tokens: int = _env_int("CHUNK_SIZE_TOKENS", "500")
    chunk_overlap_tokens: int = _env_int("CHUNK_OVERLAP_TOKENS", "75")
    top_k_user_doc: int = _env_int("TOP_K_USER_DOC", "6")
    top_k_framework: int = _env_int("TOP_K_FRAMEWORK", "4")

    # Above this many tokens of total uploaded content, report generation
    # switches from a single flat LLM pass to a map-reduce pipeline: each
    # document is analyzed in token-bounded batches (map), then the
    # candidate findings are merged, deduped, and framework-mapped in a
    # final pass (reduce). Below this, a flat pass is faster and simpler.
    hierarchical_threshold_tokens: int = _env_int("HIERARCHICAL_THRESHOLD_TOKENS", "5000")
    map_batch_tokens: int = _env_int("MAP_BATCH_TOKENS", "2800")

    # ---- RAG upgrade ----
    # Tiers: "basic" = dense-only retrieval (original behavior);
    # "standard" = + hybrid BM25/RRF, chunk enrichment, heuristic query
    # condensation (no extra LLM call); "full" = + LLM condensation and
    # cross-encoder reranking (auto-disabled below rerank_min_ram_gb).
    rag_level: str = os.getenv("RAG_LEVEL", "standard")
    rerank_model: str = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
    rerank_backend: str = os.getenv("RERANK_BACKEND", "sentence-transformers")  # "none" disables
    rerank_candidate_multiplier: int = _env_int("RERANK_CANDIDATE_MULTIPLIER", "4")
    rerank_min_ram_gb: float = _env_float("RERANK_MIN_RAM_GB", "8")
    bm25_rrf_k: int = _env_int("BM25_RRF_K", "60")


def _normalize_rag_level(value: str) -> str:
    value = (value or "").strip().lower()
    return value if value in ("basic", "standard", "full") else "standard"


settings = Settings()
settings.rag_level = _normalize_rag_level(settings.rag_level)

for d in (settings.chroma_persist_dir, settings.upload_dir, settings.report_dir, settings.models_dir, settings.intel_dir, settings.metrics_dir, settings.diagnostics_dir):
    os.makedirs(d, exist_ok=True)
os.makedirs(os.path.dirname(settings.db_path), exist_ok=True)
