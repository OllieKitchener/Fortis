"""AMD (Vulkan/HIP) detection and offload decisions. No real GPU needed."""
import sys
import types

import pytest

import engine.hardware as hw
from core.config import settings


class _FakeWinreg(types.ModuleType):
    """Mimics the display-adapter registry class of a PC with an iGPU + RX 7800 XT."""
    HKEY_LOCAL_MACHINE = object()
    ADAPTERS = {
        "0000": {"DriverDesc": "AMD Radeon(TM) Graphics", "ProviderName": "Advanced Micro Devices, Inc.",
                 "HardwareInformation.qwMemorySize": 512 * 1024 ** 2},
        "0001": {"DriverDesc": "AMD Radeon RX 7800 XT", "ProviderName": "Advanced Micro Devices, Inc.",
                 "HardwareInformation.qwMemorySize": (16 * 1024 ** 3).to_bytes(8, "little")},
        "Properties": {},
    }

    class _Key:
        def __init__(self, data): self.data = data
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def OpenKey(self, parent, sub):
        if isinstance(parent, self._Key) and parent.data is self.ADAPTERS:
            return self._Key(self.ADAPTERS[sub])
        return self._Key(self.ADAPTERS)

    def EnumKey(self, key, i):
        names = list(self.ADAPTERS)
        if i >= len(names):
            raise OSError
        return names[i]

    def QueryValueEx(self, key, name):
        if name not in key.data:
            raise OSError
        return (key.data[name], 3)


@pytest.fixture
def fake_windows(monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Windows")
    monkeypatch.setitem(sys.modules, "winreg", _FakeWinreg("winreg"))


def test_registry_reports_true_vram_not_the_4gb_adapterram_cap(fake_windows):
    gpus = hw.list_gpus()
    assert ("AMD Radeon RX 7800 XT", "amd", pytest.approx(16.0)) in gpus
    assert hw.amd_vram_gb() == pytest.approx(16.0)   # discrete card, not the 0.5 GB iGPU
    assert hw.amd_gpu_name() == "AMD Radeon RX 7800 XT"


def test_amd_free_vram_subtracts_desktop_reserve(fake_windows):
    assert hw.amd_free_vram_gb() == pytest.approx(16.0 - hw._AMD_RESERVE_GB)


def test_no_registry_means_no_gpu(monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Windows")
    monkeypatch.setitem(sys.modules, "winreg", None)  # import fails
    assert hw.list_gpus() == [] and hw.amd_vram_gb() == 0.0


def test_cpu_only_build_is_not_offload_ready(monkeypatch):
    monkeypatch.setattr(hw, "amd_vram_gb", lambda: 16.0)
    monkeypatch.setattr(hw, "llama_gpu_backend", lambda: "")
    assert hw.amd_offload_ready() is False and hw.can_use_gpu() is False


def test_vulkan_build_enables_gpu_and_vram_for_tier_selection(monkeypatch):
    monkeypatch.setattr(hw, "amd_vram_gb", lambda: 16.0)
    monkeypatch.setattr(hw, "amd_gpu_name", lambda: "AMD Radeon RX 7800 XT")
    monkeypatch.setattr(hw, "llama_gpu_backend", lambda: "vulkan")
    monkeypatch.setattr(hw, "_vram_gb", lambda: 0.0)
    assert hw.can_use_gpu() is True
    d = hw.detect()
    assert d.vram_gb == pytest.approx(16.0) and d.has_amd and not d.has_nvidia


def test_cpu_build_reports_zero_vram_but_flags_amd(monkeypatch):
    monkeypatch.setattr(hw, "amd_vram_gb", lambda: 16.0)
    monkeypatch.setattr(hw, "llama_gpu_backend", lambda: "")
    monkeypatch.setattr(hw, "_vram_gb", lambda: 0.0)
    d = hw.detect()
    assert d.vram_gb == 0.0 and d.has_amd


def test_llama_gpu_backend_reads_capability_and_lib_names(monkeypatch, tmp_path):
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "ggml-vulkan.dll").write_bytes(b"")
    fake = types.ModuleType("llama_cpp")
    fake.__file__ = str(tmp_path / "__init__.py")
    fake.llama_supports_gpu_offload = lambda: True
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    monkeypatch.undo()  # restore real engine.hardware.llama_gpu_backend (autouse stub)
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    assert hw.llama_gpu_backend() == "vulkan"
    fake.llama_supports_gpu_offload = lambda: False
    assert hw.llama_gpu_backend() == ""


def test_auto_layers_full_offload_on_16gb_amd(monkeypatch, tmp_path):
    import engine.llama_engine as le
    gguf = tmp_path / "m.gguf"; gguf.write_bytes(b"\0" * (4 * 1024 ** 2))
    monkeypatch.setattr(settings, "n_gpu_layers", -1)
    monkeypatch.setattr(settings, "n_ctx", 12288)
    monkeypatch.setattr(hw, "can_use_cuda", lambda: False)
    monkeypatch.setattr(hw, "amd_offload_ready", lambda: True)
    monkeypatch.setattr(hw, "amd_free_vram_gb", lambda: 14.5)
    monkeypatch.setattr(hw, "free_vram_gb", lambda: 0.0)
    monkeypatch.setattr(le, "_model_size_gb", lambda p: 3.9)
    assert le._auto_gpu_layers(str(gguf)) == 999


def test_vulkan_oom_errors_are_retryable():
    import engine.llama_engine as le
    assert le._is_cuda_oom_error(RuntimeError("vk::Device::allocateMemory: ErrorOutOfDeviceMemory"))
    assert le._is_generic_load_failure(ValueError("Failed to load model from file: x.gguf"))
    assert not le._is_generic_load_failure(ValueError("tokenizer mismatch"))


def test_vk_device_setting_exported_before_load(monkeypatch, tmp_path):
    import os, engine.llama_engine as le
    fake = types.ModuleType("llama_cpp")
    class L:
        def __init__(self, **kw): pass
        def create_chat_completion(self, **kw): return {}
    fake.Llama = L
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    gguf = tmp_path / "m.gguf"; gguf.write_bytes(b"\0" * 1024)
    monkeypatch.setattr(le, "current_model_path", lambda: str(gguf))
    monkeypatch.setattr(settings, "vk_device", "1")
    monkeypatch.setattr(settings, "n_gpu_layers", 0)
    monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising=False)
    saved = dict(le._STATE); le._STATE.update(model=None, path=None, error=None, offload_level=None)
    try:
        le._load_sync()
        assert os.environ["GGML_VK_VISIBLE_DEVICES"] == "1"
    finally:
        os.environ.pop("GGML_VK_VISIBLE_DEVICES", None)
        le._STATE.clear(); le._STATE.update(saved)


def test_vulkan_build_beats_stale_cuda_marker(monkeypatch):
    """setup.ps1 used to write the CUDA marker for any engine; a Vulkan build must still report vulkan."""
    import engine.llama_engine as le
    monkeypatch.setitem(sys.modules, "llama_cpp", types.ModuleType("llama_cpp"))
    monkeypatch.setattr("engine.hardware.cuda_marker_exists", lambda: True)
    monkeypatch.setattr("engine.hardware.llama_gpu_backend", lambda: "vulkan")
    assert le._backend_wheel() == "vulkan"
    monkeypatch.setattr("engine.hardware.llama_gpu_backend", lambda: "")
    assert le._backend_wheel() == "cuda"   # marker still honoured for a plain NVIDIA setup
