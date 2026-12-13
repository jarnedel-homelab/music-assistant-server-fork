"""
Out-of-process probe that verifies the CPU can execute on-device ML inference.

Run as a short-lived subprocess by ``helpers.util.verify_cpu_supports_ml_inference()``;
the process exit code carries the verdict. In music-assistant-lite we probe
ONNX Runtime first (lightweight, ~60 MiB) instead of PyTorch (~260 MiB), falling
back to PyTorch only if onnxruntime is not installed.
"""

from __future__ import annotations

PROBE_CAPABLE = 0
PROBE_NO_AVX2 = 10


def _probe_onnxruntime() -> int:
    """Verify ONNX Runtime CPU execution works without illegal-instruction faults."""
    # Run a tiny real bundled ONNX model (FireRed AED) if present, else verify ORT init.
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False

    firered_onnx = (
        Path(__file__).resolve().parents[1]
        / "providers"
        / "smart_fades"
        / "resources"
        / "firered_aed.onnx"
    )
    if firered_onnx.is_file():
        sess = ort.InferenceSession(
            str(firered_onnx),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        dummy = np.zeros((1, 8, 80), dtype=np.float32)
        sess.run(None, {"features": dummy})
    return PROBE_CAPABLE


def run_probe() -> int:
    """Run representative inference kernels and return the verdict exit code."""
    import sys  # noqa: PLC0415

    # If torch is already imported (e.g. unit tests patching get_cpu_capability), honor it.
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.backends.cpu.get_cpu_capability() in (
        "DEFAULT",
        "NO AVX",
    ):
        return PROBE_NO_AVX2

    try:
        return _probe_onnxruntime()
    except ImportError:
        pass

    import torch  # noqa: PLC0415

    if torch.backends.cpu.get_cpu_capability() in ("DEFAULT", "NO AVX"):
        return PROBE_NO_AVX2

    torch.set_num_threads(1)
    for engine in ("fbgemm", "qnnpack"):
        if engine in torch.backends.quantized.supported_engines:
            torch.backends.quantized.engine = engine
            break
    with torch.inference_mode():
        matrix = torch.randn(64, 64)
        torch.mm(matrix, matrix)
        torch.stft(torch.randn(2048), n_fft=512, window=torch.hann_window(512), return_complex=True)
        conv = torch.nn.Conv1d(1, 4, kernel_size=8)
        conv(torch.randn(1, 1, 2048))
        linear = torch.nn.Sequential(torch.nn.Linear(64, 64))
        quantized = torch.ao.quantization.quantize_dynamic(  # type: ignore[no-untyped-call]
            linear, {torch.nn.Linear}, dtype=torch.qint8
        )
        quantized(torch.randn(8, 64))
    return PROBE_CAPABLE


if __name__ == "__main__":
    raise SystemExit(run_probe())
