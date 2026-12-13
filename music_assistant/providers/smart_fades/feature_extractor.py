"""Pure-NumPy log-mel spectrogram feature extractor for Beat This model (zero torch/torchaudio)."""

from __future__ import annotations

import asyncio
import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import numpy.typing as npt


def _slaney_mel_fbanks(
    sr: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
) -> npt.NDArray[np.float32]:
    """Pure-NumPy Slaney mel filterbank matching torchaudio.functional.melscale_fbanks."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def _hz_to_mel(hz: Any) -> npt.NDArray[np.float64]:
        arr = np.asarray(hz, dtype=np.float64)
        return np.where(
            arr >= min_log_hz,
            min_log_mel + np.log(np.maximum(arr, 1e-12) / min_log_hz) / logstep,
            arr / f_sp,
        )

    def _mel_to_hz(mel: Any) -> npt.NDArray[np.float64]:
        arr = np.asarray(mel, dtype=np.float64)
        return np.where(
            arr >= min_log_mel,
            min_log_hz * np.exp(logstep * (arr - min_log_mel)),
            f_sp * arr,
        )

    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    m_pts = np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2, dtype=np.float64)
    f_pts = _mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[np.newaxis, :] - all_freqs[:, np.newaxis]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    return np.asarray(fb, dtype=np.float32)


class AdvancedBeatFeatureExtractor:
    """
    Streaming pure-NumPy log-mel extractor matching Beat This! LogMelSpect.

    Matches ``torchaudio.transforms.MelSpectrogram`` with:
    - sample_rate=22050, n_fft=1024, hop_length=441
    - f_min=30, f_max=11000, n_mels=128
    - mel_scale="slaney", normalized="frame_length", power=1, center=True
    """

    def __init__(
        self,
        sample_rate: int = 22050,
        n_fft: int = 1024,
        hop_length: int = 441,
        n_mels: int = 128,
        fmin: float = 30.0,
        fmax: float = 11000.0,
        device: str = "cpu",
        offload: Callable[..., Awaitable[Any]] | None = None,
    ):
        """Initialize the pure-NumPy streaming log-mel extractor."""
        self._offload = offload
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.sample_rate = sample_rate
        self._device = device
        self._n_mels = n_mels

        self._frames_to_delay = math.ceil((n_fft // 2) / hop_length)
        self._total_samples = 0
        self._keep_samples = n_fft + self._frames_to_delay * hop_length
        self._prev_samples: np.ndarray | None = None

        self._window: npt.NDArray[np.float32] = (
            0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)
        ).astype(np.float32)
        self._inv_sqrt_nfft = np.float32(1.0 / math.sqrt(n_fft))
        self._mel_fbanks = _slaney_mel_fbanks(sample_rate, n_fft, n_mels, fmin, fmax)
        self._last_output_frame = -1

    async def process_pcm(self, pcm: np.ndarray) -> np.ndarray:
        """Process a PCM chunk and return log-mel features shaped (T, n_mels)."""

        def _process_sync() -> np.ndarray:
            chunk_start = self._total_samples
            chunk_end = chunk_start + len(pcm)

            if chunk_start == 0:
                first_frame = 0
            elif self._last_output_frame >= 0:
                first_frame = self._last_output_frame + 1
            else:
                first_frame = (chunk_start + self.hop_length - 1) // self.hop_length

            last_frame = (chunk_end - 1) // self.hop_length
            output_last_frame = last_frame - self._frames_to_delay

            if output_last_frame < first_frame:
                if self._prev_samples is not None:
                    combined = np.concatenate([self._prev_samples, pcm])
                else:
                    combined = pcm
                self._prev_samples = combined[-self._keep_samples :].copy()
                self._total_samples = chunk_end
                return np.array([], dtype=np.float32).reshape(0, self._n_mels)

            needed_start = max(0, first_frame * self.hop_length - self.n_fft // 2)
            audio_start = (needed_start // self.hop_length) * self.hop_length

            if self._prev_samples is not None and audio_start < chunk_start:
                prev_needed = chunk_start - audio_start
                prev_to_use = self._prev_samples[-prev_needed:]
                audio_segment = np.concatenate([prev_to_use, pcm])
            else:
                audio_segment = pcm
                audio_start = chunk_start

            self._prev_samples = audio_segment[-self._keep_samples :].copy()
            self._total_samples = chunk_end

            features = self._compute_log_mel(np.asarray(audio_segment, dtype=np.float32))

            segment_first_global_frame = audio_start // self.hop_length
            start_in_segment = max(0, first_frame - segment_first_global_frame)
            end_in_segment = min(len(features), output_last_frame - segment_first_global_frame + 1)

            self._last_output_frame = output_last_frame
            return features[start_in_segment:end_in_segment]

        if self._offload is not None:
            offloaded: np.ndarray = await self._offload(_process_sync)
            return offloaded
        return await asyncio.to_thread(_process_sync)

    async def finalize(self) -> np.ndarray:
        """Flush delayed frames and process any remaining samples."""

        def _finalize_sync() -> np.ndarray:
            if self._prev_samples is None or len(self._prev_samples) == 0:
                return np.array([], dtype=np.float32).reshape(0, self._n_mels)

            if len(self._prev_samples) <= self.n_fft // 2:
                return np.array([], dtype=np.float32).reshape(0, self._n_mels)

            total_frames = 1 + self._total_samples // self.hop_length
            extra_count = total_frames - self._last_output_frame - 1
            if extra_count <= 0:
                return np.array([], dtype=np.float32).reshape(0, self._n_mels)

            features = self._compute_log_mel(np.asarray(self._prev_samples, dtype=np.float32))
            return features[-extra_count:]

        if self._offload is not None:
            offloaded: np.ndarray = await self._offload(_finalize_sync)
            return offloaded
        return await asyncio.to_thread(_finalize_sync)

    def reset(self) -> None:
        """Reset state for processing a new audio stream."""
        self._total_samples = 0
        self._prev_samples = None
        self._last_output_frame = -1

    def _compute_log_mel(self, audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Compute log1p(1000 * mel) frames shaped (T, n_mels)."""
        pad = self.n_fft // 2
        padded = np.pad(audio, (pad, pad), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, self.n_fft)[:: self.hop_length]
        spec = np.abs(np.fft.rfft(frames * self._window, axis=1)).astype(np.float32)
        spec *= self._inv_sqrt_nfft
        mel = spec @ self._mel_fbanks
        return np.asarray(np.log1p(1000.0 * mel), dtype=np.float32)
