"""
Isolated short-lived ONNX Runtime worker subprocess for Sonic Analysis (CLAP 2023).

Runs CLAP audio-encoder inference via ONNX Runtime without importing PyTorch,
torchaudio, or transformers into the main Music Assistant process (or even into
this worker once ``clap_2023_audio.onnx`` is cached).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import soxr

from music_assistant.helpers.ml_worker import run_worker_loop


class _ClapOnnxState:
    """Holds the ONNX Runtime session and precomputed text embeddings in the worker."""

    def __init__(self) -> None:
        self.session: ort.InferenceSession | None = None
        self.sampling_rate: int = 44100
        self.duration: int = 7
        self.logit_scale_exp: float = 33.379478
        self.text_embeddings_norm: npt.NDArray[np.float32] | None = None

    def init(
        self,
        payload: dict[str, Any],
        arrays: dict[str, npt.NDArray[Any]],
    ) -> dict[str, Any]:
        cache_dir = Path(payload["cache_dir"])
        intra_threads = max(1, int(payload.get("intra_threads", 2)))
        onnx_dir = cache_dir / "onnx"
        onnx_path = onnx_dir / "clap_2023_audio.onnx"
        meta_path = onnx_dir / "clap_2023_meta.json"
        # Prefer models pre-exported at image build time (no torch / checkpoint at runtime).
        bundled_dir = os.environ.get("MA_ONNX_MODELS_DIR")
        if bundled_dir:
            bundled_onnx = Path(bundled_dir) / "clap_2023_audio.onnx"
            bundled_meta = Path(bundled_dir) / "clap_2023_meta.json"
            if bundled_onnx.is_file() and bundled_meta.is_file():
                onnx_path, meta_path = bundled_onnx, bundled_meta

        if not (onnx_path.is_file() and meta_path.is_file()):
            # One-shot conversion in an isolated child process group so THIS worker
            # never imports torch or holds the 690 MB PyTorch checkpoint in RAM.
            onnx_dir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.Popen(  # noqa: S603
                [
                    sys.executable,
                    "-m",
                    "music_assistant.helpers.onnx_export",
                    "clap_2023",
                    "--out",
                    str(onnx_path),
                    "--meta",
                    str(meta_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=600)
            except subprocess.TimeoutExpired:
                import signal  # noqa: PLC0415

                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise RuntimeError("CLAP ONNX export timed out after 600s") from None
            if proc.returncode != 0:
                tail = (stderr or stdout or "").strip()[-1000:]
                raise RuntimeError(f"CLAP ONNX export failed (rc={proc.returncode}): {tail}")

        meta = json.loads(meta_path.read_text())
        self.sampling_rate = int(meta["sampling_rate"])
        self.duration = int(meta["duration"])
        self.logit_scale_exp = float(meta["logit_scale_exp"])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        text_emb = np.asarray(arrays["text_embeddings"], dtype=np.float32)
        norms = np.linalg.norm(text_emb, axis=-1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        self.text_embeddings_norm = (text_emb / norms).astype(np.float32)

        return {
            "sampling_rate": self.sampling_rate,
            "duration": self.duration,
            "onnx_path": str(onnx_path),
        }

    def infer_window(
        self,
        payload: dict[str, Any],
        arrays: dict[str, npt.NDArray[Any]],
    ) -> tuple[dict[str, Any], dict[str, npt.NDArray[Any]]]:
        if self.session is None or self.text_embeddings_norm is None:
            raise RuntimeError("CLAP ONNX worker is not initialized")

        window = np.asarray(arrays["window_audio"], dtype=np.float32).reshape(-1)
        source_sr = int(payload["source_sr"])
        if source_sr != self.sampling_rate:
            window = np.asarray(
                soxr.resample(window, source_sr, self.sampling_rate), dtype=np.float32
            )

        duration_samples = self.duration * self.sampling_rate
        if window.size == 0:
            window = np.zeros(duration_samples, dtype=np.float32)
        elif duration_samples >= window.size:
            repeat_factor = math.ceil(duration_samples / window.size)
            window = np.tile(window, repeat_factor)[:duration_samples]
        else:
            # Deterministic center-ish / prefix slice when longer than 7s
            window = window[:duration_samples]

        inp = np.ascontiguousarray(window.reshape(1, duration_samples), dtype=np.float32)
        raw_emb = self.session.run(None, {"audio": inp})[0]
        embedding = np.asarray(raw_emb[0], dtype=np.float32).reshape(-1)

        emb_norm = float(np.linalg.norm(embedding))
        unit_emb = embedding / emb_norm if emb_norm > 0.0 else embedding
        similarity = (self.logit_scale_exp * (self.text_embeddings_norm @ unit_emb)).astype(
            np.float32
        )

        return {}, {"embedding": embedding, "similarity": similarity}


def main() -> None:
    """Start the Sonic Analysis ONNX worker RPC loop."""
    idle_timeout = float(os.environ.get("MA_ML_WORKER_IDLE_TIMEOUT", "900"))
    state = _ClapOnnxState()
    run_worker_loop(
        {
            "init": state.init,
            "infer_window": state.infer_window,
        },
        idle_timeout=idle_timeout,
    )


if __name__ == "__main__":
    main()
