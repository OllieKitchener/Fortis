<#
 Builds llama-cpp-python with the Vulkan backend so Fortis can use an AMD GPU
 (tested target: RX 7000-series; any Vulkan 1.2 GPU should work).

 Run from the Fortis folder in PowerShell:
     powershell -ExecutionPolicy Bypass -File scripts\install-amd-gpu.ps1

 It checks the two prerequisites, builds into the project's .venv, and
 verifies that GPU offload is really available. Safe to re-run. To go back to
 the CPU build: .venv\Scripts\pip install --force-reinstall llama-cpp-python
     --only-binary :all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
#>
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Host "[X] .venv not found. Run setup.ps1 first." -ForegroundColor Red; exit 1 }

# 1. Vulkan SDK (headers + glslc shader compiler are needed to build)
if (-not $env:VULKAN_SDK -or -not (Test-Path (Join-Path $env:VULKAN_SDK "Bin\glslc.exe"))) {
    Write-Host "[X] Vulkan SDK not found." -ForegroundColor Red
    Write-Host "    Install it, then open a NEW PowerShell window and re-run this script:"
    Write-Host "      winget install KhronosGroup.VulkanSDK"
    exit 1
}
Write-Host "[ok] Vulkan SDK: $env:VULKAN_SDK"

# 2. MSVC C++ build tools
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$haveMsvc = $false
if (Test-Path $vswhere) {
    $found = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($found) { $haveMsvc = $true }
}
if (-not $haveMsvc) {
    Write-Host "[X] Visual Studio C++ Build Tools not found." -ForegroundColor Red
    Write-Host "    Install them (several GB), then re-run this script:"
    Write-Host '      winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"'
    exit 1
}
Write-Host "[ok] MSVC build tools found"

# 3. Build (10-20 minutes the first time)
Write-Host "[..] Building llama-cpp-python with Vulkan. This takes a while..."
$env:CMAKE_ARGS = "-DGGML_VULKAN=on"
$env:FORCE_CMAKE = "1"
& $py -m pip install --upgrade pip --quiet
& $py -m pip install llama-cpp-python --force-reinstall --no-cache-dir --no-binary llama-cpp-python
if ($LASTEXITCODE -ne 0) {
    Write-Host "[X] Build failed. Retry from the 'x64 Native Tools Command Prompt for VS 2022'" -ForegroundColor Red
    Write-Host "    (same command: set CMAKE_ARGS=-DGGML_VULKAN=on, then pip install as above)."
    exit 1
}

# 4. Verify
$check = & $py -c "import llama_cpp; print(llama_cpp.llama_supports_gpu_offload())"
if ($check.Trim() -ne "True") {
    Write-Host "[X] Built, but llama.cpp reports no GPU offload support." -ForegroundColor Red
    exit 1
}
Write-Host "[ok] GPU offload available (Vulkan)." -ForegroundColor Green
Write-Host ""
Write-Host "Next: start Fortis normally. The log should show n_gpu_layers=999 (or a smaller number)."
Write-Host "If the integrated Radeon is picked instead of the RX card, list devices with"
Write-Host "  vulkaninfo --summary"
Write-Host "and set FORTIS_VK_DEVICE=<index of the RX card> before launching."
