"""
Isolated short-lived ONNX Runtime worker subprocess for Smart Fades.

Runs Beat This!, S-KEY (VQT + ChromaNet), and FireRed AED via ONNX Runtime
without importing PyTorch, torchaudio, beat_this, or nnAudio into the main
Music Assistant process (or into this worker once ``beat_this_small0.onnx`` is cached).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort

from music_assistant.helpers.ml_worker import run_worker_loop

_RESOURCES_DIR = Path(__file__).parent / "resources"
_FIRERED_ONNX = _RESOURCES_DIR / "firered_aed.onnx"
_SKEY_VQT_ONNX = _RESOURCES_DIR / "skey_vqt.onnx"
_SKEY_CHROMANET_ONNX = _RESOURCES_DIR / "skey_chromanet.onnx"


def _make_session(model_path: Path, intra_threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, intra_threads)
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = False
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


class _SmartFadesOnnxState:
    """Holds all Smart Fades ONNX Runtime sessions inside the worker subprocess."""

    def __init__(self) -> None:
        self.beat_this: ort.InferenceSession | None = None
        self.skey_vqt: ort.InferenceSession | None = None
        self.skey_chromanet: ort.InferenceSession | None = None
        self.firered: ort.InferenceSession | None = None

    def init(
        self,
        payload: dict[str, Any],
        _arrays: dict[str, npt.NDArray[Any]],
    ) -> dict[str, Any]:
        cache_dir = Path(payload["cache_dir"])
        intra_threads = max(1, int(payload.get("intra_threads", 2)))
        onnx_dir = cache_dir / "onnx"
        beat_this_onnx = onnx_dir / "beat_this_small0.onnx"
        # Prefer the model pre-exported at image build time (no torch at runtime).
        bundled_dir = os.environ.get("MA_ONNX_MODELS_DIR")
        if bundled_dir and (Path(bundled_dir) / "beat_this_small0.onnx").is_file():
            beat_this_onnx = Path(bundled_dir) / "beat_this_small0.onnx"

        if not beat_this_onnx.is_file():
            onnx_dir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.Popen(  # noqa: S603
                [
                    sys.executable,
                    "-m",
                    "music_assistant.helpers.onnx_export",
                    "beat_this",
                    "--out",
                    str(beat_this_onnx),
                    "--checkpoint",
                    "small0",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=300)
            except subprocess.TimeoutExpired:
                import signal  # noqa: PLC0415

                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise RuntimeError("Beat This ONNX export timed out after 300s") from None
            if proc.returncode != 0:
                tail = (stderr or stdout or "").strip()[-1000:]
                raise RuntimeError(f"Beat This ONNX export failed (rc={proc.returncode}): {tail}")

        self.beat_this = _make_session(beat_this_onnx, intra_threads)
        self.skey_vqt = _make_session(_SKEY_VQT_ONNX, intra_threads)
        self.skey_chromanet = _make_session(_SKEY_CHROMANET_ONNX, intra_threads)
        self.firered = _make_session(_FIRERED_ONNX, intra_threads)
        return {"status": "ready"}

    def skey_vqt_infer(
        self,
        _payload: dict[str, Any],
        arrays: dict[str, npt.NDArray[Any]],
    ) -> tuple[dict[str, Any], dict[str, npt.NDArray[Any]]]:
        if self.skey_vqt is None:
            raise RuntimeError("Smart Fades worker not initialized")
        pcm = np.asarray(arrays["pcm"], dtype=np.float32).reshape(1, -1)
        vqt_out = self.skey_vqt.run(None, {"audio": pcm})[0]
        # Crop to height 84 starting at index 0 (equivalent to CropCQT(84)(vqt_out, [0]))
        cropped = np.ascontiguousarray(vqt_out[:, :, :84, :], dtype=np.float32)
        return {}, {"vqt": cropped}

    def skey_chromanet_infer(
        self,
        _payload: dict[str, Any],
        arrays: dict[str, npt.NDArray[Any]],
    ) -> tuple[dict[str, Any], dict[str, npt.NDArray[Any]]]:
        if self.skey_chromanet is None:
            raise RuntimeError("Smart Fades worker not initialized")
        vqt = np.ascontiguousarray(arrays["vqt"], dtype=np.float32)
        probs = self.skey_chromanet.run(None, {"vqt": vqt})[0]
        return {"key_idx": int(np.argmax(probs, axis=-1)[0])}, {}

    def beat_window_infer(
        self,
        _payload: dict[str, Any],
        arrays: dict[str, npt.NDArray[Any]],
    ) -> tuple[dict[str, Any], dict[str, npt.NDArray[Any]]]:
        if self.beat_this is None:
            raise RuntimeError("Smart Fades worker not initialized")
        win = np.ascontiguousarray(arrays["window"], dtype=np.float32)
        if win.ndim == 2:
            win = win[np.newaxis, :, :]
        beat, downbeat = self.beat_this.run(None, {"spect": win})
        return {}, {
            "beat": np.asarray(beat[0], dtype=np.float32),
            "downbeat": np.asarray(downbeat[0], dtype=np.float32),
        }

    def firered_chunk_infer(
        self,
        _payload: dict[str, Any],
        arrays: dict[str, npt.NDArray[Any]],
    ) -> tuple[dict[str, Any], dict[str, npt.NDArray[Any]]]:
        if self.firered is None:
            raise RuntimeError("Smart Fades worker not initialized")
        feats = np.ascontiguousarray(arrays["features"], dtype=np.float32)
        if feats.ndim == 2:
            feats = feats[np.newaxis, :, :]
        probs = self.firered.run(None, {"features": feats})[0]
        return {}, {"probabilities": np.asarray(probs[0], dtype=np.float32)}


def main() -> None:
    """Start the Smart Fades ONNX worker RPC loop."""
    idle_timeout = float(os.environ.get("MA_ML_WORKER_IDLE_TIMEOUT", "900"))
    state = _SmartFadesOnnxState()
    run_worker_loop(
        {
            "init": state.init,
            "skey_vqt": state.skey_vqt_infer,
            "skey_chromanet": state.skey_chromanet_infer,
            "beat_window": state.beat_window_infer,
            "firered_chunk": state.firered_chunk_infer,
        },
        idle_timeout=idle_timeout,
    )


if __name__ == "__main__":
    main()
