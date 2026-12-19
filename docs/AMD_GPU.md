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
| `FORTIS_N_CTX` | Context window; larger costs VRAM |
| `FORTIS_N_THREADS` | CPU threads; set to physical core count |

If GPU loading fails (out of memory or driver error) Fortis retries with fewer
layers, then falls back to CPU, so it still starts.
