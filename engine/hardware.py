"""
Hardware detection for model tier selection.

Detects, best-effort and without hard dependencies:
- NVIDIA VRAM, total and free (pynvml if available, else nvidia-smi CLI)
- system RAM
- logical core count (hyperthreading-adjusted estimate for worker threads)
- CUDA availability for llama.cpp (presence of an NVIDIA driver is treated
  as the proxy; whether the installed wheel actually has CUDA is checked by
  the setup script at install time and recorded to a marker file)
"""
import ctypes
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from typing import Dict


@dataclass
class Hardware:
    ram_gb: float
    vram_gb: float          # usable GPU memory: NVIDIA, or AMD when llama.cpp can offload to it
    has_nvidia: bool
    has_amd: bool = False   # an AMD GPU was found (whether or not llama.cpp can use it)
    gpu_name: str = ""


def cuda_marker_exists() -> bool:
    """True when the setup script recorded a verified CUDA llama-cpp wheel."""
    marker = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".llama-cuda-ok")
    return os.path.exists(marker)


def can_use_cuda() -> bool:
    """True when the llama-cpp wheel is believed to have CUDA support: an
    NVIDIA GPU is present AND the install-time marker was written by the
    setup script (which verified the CUDA wheel imported)."""
    return _vram_gb() > 0.0 and cuda_marker_exists()


# ---- AMD / generic GPU support (Vulkan or HIP builds of llama.cpp) -------------
#
# NVIDIA is probed through pynvml/nvidia-smi above. AMD cards expose no such
# CLI on Windows, and Win32_VideoController.AdapterRAM is a 32-bit field that
# caps at ~4 GB, so the real size is read from the display-adapter registry
# key (Windows) or amdgpu sysfs (Linux).

_AMD_RESERVE_GB = 1.5   # leave room for the desktop/compositor on Windows
_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


def _vendor_of(text: str) -> str:
    t = (text or "").lower()
    if "nvidia" in t:
        return "nvidia"
    if "amd" in t or "radeon" in t or "advanced micro" in t:
        return "amd"
    if "intel" in t:
        return "intel"
    return ""


def _as_int(value) -> int:
    if isinstance(value, (bytes, bytearray)):
        return int.from_bytes(bytes(value)[:8], "little")
    try:
        return int(value)
    except Exception:
        return 0


def _windows_gpus() -> list:
    """[(name, vendor, vram_gb)] from the display-adapter registry class."""
    import winreg  # type: ignore

    def val(key, name):
        try:
            return winreg.QueryValueEx(key, name)[0]
        except OSError:
            return None

    gpus = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS) as cls:
        i = 0
        while True:
            try:
                sub = winreg.EnumKey(cls, i)
            except OSError:
                break
            i += 1
            if not sub.isdigit():
                continue
            try:
                with winreg.OpenKey(cls, sub) as k:
                    name = val(k, "DriverDesc") or ""
                    if not name:
                        continue
                    vendor = _vendor_of(f"{name} {val(k, 'ProviderName') or ''}")
                    mem = _as_int(val(k, "HardwareInformation.qwMemorySize"))
                    if mem <= 0:
                        mem = _as_int(val(k, "HardwareInformation.MemorySize"))
                    gpus.append((str(name), vendor, mem / (1024 ** 3)))
            except OSError:
                continue
    return gpus


def _linux_amd_gpus() -> list:
    import glob
    gpus = []
    for dev in glob.glob("/sys/class/drm/card*/device"):
        try:
            with open(os.path.join(dev, "vendor")) as f:
                if f.read().strip().lower() != "0x1002":
                    continue
            with open(os.path.join(dev, "mem_info_vram_total")) as f:
                total = int(f.read().strip())
        except Exception:
            continue
        gpus.append(("AMD GPU", "amd", total / (1024 ** 3)))
    return gpus


def list_gpus() -> list:
    """Best-effort [(name, vendor, vram_gb)]. Never raises."""
    try:
        if platform.system() == "Windows":
            return _windows_gpus()
        if platform.system() == "Linux":
            return _linux_amd_gpus()
    except Exception:
        pass
    return []


def amd_vram_gb() -> float:
    """Dedicated VRAM of the largest AMD GPU (the integrated one is ignored
    because the discrete card is always larger); 0.0 when none is found."""
    sizes = [v for _, vendor, v in list_gpus() if vendor == "amd"]
    return max(sizes) if sizes else 0.0


def amd_gpu_name() -> str:
    best = max(((v, n) for n, vendor, v in list_gpus() if vendor == "amd"), default=None)
    return best[1] if best else ""


def amd_free_vram_gb() -> float:
    """Free VRAM on the AMD GPU. Exact on Linux (sysfs); on Windows there is
    no cheap query, so total minus a fixed desktop reserve is used."""
    total = amd_vram_gb()
    if total <= 0:
        return 0.0
    if platform.system() == "Linux":
        import glob
        for dev in glob.glob("/sys/class/drm/card*/device"):
            try:
                with open(os.path.join(dev, "vendor")) as f:
                    if f.read().strip().lower() != "0x1002":
                        continue
                with open(os.path.join(dev, "mem_info_vram_total")) as f:
                    t = int(f.read().strip())
                with open(os.path.join(dev, "mem_info_vram_used")) as f:
                    u = int(f.read().strip())
                return max(0.0, (t - u) / (1024 ** 3))
            except Exception:
                continue
    return max(0.0, total - _AMD_RESERVE_GB)


def llama_gpu_backend() -> str:
    """GPU backend compiled into the installed llama-cpp-python: 'cuda',
    'vulkan', 'hip', 'metal', 'sycl', 'gpu' (unknown flavour) or '' for a
    CPU-only build / no llama_cpp. Uses llama.cpp's own capability query."""
    try:
        import llama_cpp  # type: ignore
        if not bool(llama_cpp.llama_supports_gpu_offload()):
            return ""
    except Exception:
        return ""
    try:
        lib = os.path.join(os.path.dirname(llama_cpp.__file__), "lib")
        names = " ".join(os.listdir(lib)).lower()
        for key, label in (("ggml-vulkan", "vulkan"), ("ggml-hip", "hip"), ("ggml-cuda", "cuda"),
                           ("ggml-metal", "metal"), ("ggml-sycl", "sycl")):
            if key in names:
                return label
    except Exception:
        pass
    return "gpu"


def amd_offload_ready() -> bool:
    """AMD GPU present AND llama.cpp was built with a backend that can use it."""
    return amd_vram_gb() > 0.0 and llama_gpu_backend() in ("vulkan", "hip", "gpu")


def can_use_gpu() -> bool:
    """CUDA (NVIDIA) or Vulkan/HIP (AMD) offload is available."""
    return can_use_cuda() or amd_offload_ready()


def gpu_free_vram_gb() -> float:
    """Free VRAM on whichever GPU llama.cpp will offload to."""
    free = free_vram_gb()
    if free > 0.0:
        return free
    return amd_free_vram_gb() if amd_offload_ready() else 0.0


def free_vram_gb() -> float:
    """Free (not total) VRAM on GPU 0, used to size partial layer offload.
    0.0 when no NVIDIA GPU is present or the query fails."""
    try:
        import pynvml  # type: ignore
        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            return pynvml.nvmlDeviceGetMemoryInfo(h).free / (1024 ** 3)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(
                [smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            mb = int(out.stdout.strip().splitlines()[0])
            return mb / 1024.0
        except Exception:
            pass
    return 0.0


def physical_core_estimate() -> int:
    """Best-effort physical core count for llama.cpp worker threads: the
    logical count, halved when >= 16 logical CPUs (hyperthreading SMT
    assumption). settings.n_threads > 0 overrides the estimate."""
    try:
        from core.config import settings
        if settings.n_threads > 0:
            return int(settings.n_threads)
    except Exception:
        pass
    logical = os.cpu_count() or 0
    if logical >= 16:
        logical //= 2
    return max(1, logical)


def _ram_gb() -> float:
    try:
        if platform.system() == "Windows":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return stat.ullTotalPhys / (1024 ** 3)
        else:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) / (1024 ** 2)
    except Exception:
        pass
    return 8.0  # conservative default


def _vram_gb() -> float:
    # 1) pynvml if installed
    try:
        import pynvml  # type: ignore
        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            return pynvml.nvmlDeviceGetMemoryInfo(h).total / (1024 ** 3)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    # 2) nvidia-smi CLI
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(
                [smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            mb = int(out.stdout.strip().splitlines()[0])
            return mb / 1024.0
        except Exception:
            pass
    return 0.0


def _has_nvidia() -> bool:
    return _vram_gb() > 0.0


def detect() -> Hardware:
    nv = _vram_gb()
    amd = amd_vram_gb()
    vram = nv
    name = ""
    if nv <= 0.0 and amd > 0.0 and amd_offload_ready():
        # only advertise AMD VRAM for tier selection when it will really be used
        vram = amd
    if amd > 0.0:
        name = amd_gpu_name()
    return Hardware(ram_gb=_ram_gb(), vram_gb=vram, has_nvidia=nv > 0.0, has_amd=amd > 0.0, gpu_name=name)


def suggest_tiers(hw: Hardware) -> Dict[str, str]:
    """Picks model tier ids for each role based on hardware.
    
    Matrix:
    - vram_gb >= 5.5  -> {"chat": "8b-llama", "grc": "8b-llama", "code": "7b-coder", "osint": "7b-r1", "cti": "8b-llama"}
    - vram_gb >= 3.5  -> {"chat": "4b", "grc": "4b", "code": "3b-coder", "osint": "4b", "cti": "4b"}
    - vram_gb >= 1.8 or ram_gb >= 16 -> {"chat": "2b", "grc": "3b-llama", "code": "3b-coder", "osint": "2b", "cti": "2b"}
    - ram_gb >= 8 -> {"chat": "2b", "grc": "2b", "code": "1.5b-coder", "osint": "2b", "cti": "2b"}
    - else -> {"chat": "0.8b", "grc": "0.8b", "code": "1.5b-coder", "osint": "0.8b", "cti": "0.8b"}
    """
    from engine.model_manager import TIERS
    
    def _fallback(tier_id: str) -> str:
        return tier_id if tier_id in TIERS else "4b"
    
    if hw.vram_gb >= 5.5:
        return {
            "chat": _fallback("8b-llama"),
            "grc": _fallback("8b-llama"),
            "code": _fallback("7b-coder"),
            "osint": _fallback("7b-r1"),
            "cti": _fallback("8b-llama"),
        }
    if hw.vram_gb >= 3.5:
        return {
            "chat": _fallback("4b"),
            "grc": _fallback("4b"),
            "code": _fallback("3b-coder"),
            "osint": _fallback("4b"),
            "cti": _fallback("4b"),
        }
    if hw.vram_gb >= 1.8 or hw.ram_gb >= 16:
        return {
            "chat": _fallback("2b"),
            "grc": _fallback("3b-llama"),
            "code": _fallback("3b-coder"),
            "osint": _fallback("2b"),
            "cti": _fallback("2b"),
        }
    if hw.ram_gb >= 8:
        return {
            "chat": _fallback("2b"),
            "grc": _fallback("2b"),
            "code": _fallback("1.5b-coder"),
            "osint": _fallback("2b"),
            "cti": _fallback("2b"),
        }
    return {
        "chat": _fallback("0.8b"),
        "grc": _fallback("0.8b"),
        "code": _fallback("1.5b-coder"),
        "osint": _fallback("0.8b"),
        "cti": _fallback("0.8b"),
    }


def suggest_tier(hw: Hardware) -> str:
    """Picks a model tier id for chat role. Delegates to suggest_tiers()."""
    return suggest_tiers(hw)["chat"]
