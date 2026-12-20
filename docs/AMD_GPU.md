# Running Fortis on an AMD GPU

Fortis runs models in-process through `llama-cpp-python`. The prebuilt Windows
wheels are CPU-only (or CUDA for NVIDIA), so AMD needs a one-time build with
the **Vulkan** backend.

1. `winget install KhronosGroup.VulkanSDK` (then open a new PowerShell)
2. `winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"`
3. `powershell -ExecutionPolicy Bypass -File scripts\install-amd-gpu.ps1`
4. Start Fortis. The log line should read `n_gpu_layers=999` (full offload), and the UI
   status line shows `GPU: all layers offloaded (VULKAN)`.

Environment variables (all optional):

| Variable | Purpose |
|---|---|
| `FORTIS_N_GPU_LAYERS` | `-1` auto (default), `0` force CPU, `999` force full offload |
| `FORTIS_VK_DEVICE` | Vulkan device index if the integrated GPU is chosen instead of the discrete card |
| `FORTIS_FLASH_ATTN=1` | Try flash attention (less KV memory, faster long prompts) |
| `FORTIS_N_CTX` | Force a context window size (tokens). Overrides the per-model default and the automatic sizing |
| `FORTIS_VRAM_BUDGET_GB` | VRAM Fortis may plan around, e.g. `14`. Default 0 = use the free VRAM. With a GPU build the context window grows to the largest size that fits this budget |
| `FORTIS_N_CTX_MAX` | Ceiling for the automatic context size (default 32768) |
| `FORTIS_REPORT_MAX_TOKENS` | Reply budget for reports. Default 0 = auto (3072 at an 8k window, up to 8192 at 32k) |
| `FORTIS_N_THREADS` | CPU threads; set to physical core count |

If GPU loading fails (out of memory or driver error) Fortis retries with fewer
layers, then falls back to CPU, so it still starts.

## Why VRAM is not "tokens"

Tokens are limited by the **context window** (prompt + reply) and by the reply budget for a
report. VRAM only matters because a bigger window needs more KV-cache memory: model weights
(about 4-6 GB) plus the KV cache (about 1-2 GB per 8k tokens) is what fills the card. Fortis
sizes the window from your free VRAM when a GPU build is installed; on the CPU-only build the
window stays at the model default unless you set `FORTIS_N_CTX`.
