"""Per-block spectral/timbral feature extraction and AudioAnalysisData collapse."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from music_assistant.models.audio_analysis import AudioAnalysisData

_TIME_SERIES_BINS = 1800
_SILENCE_THRESHOLD = 0.01

_STFT_N_FFT = 2048
_STFT_HOP = 512

# Symmetric Hann window (matches scipy/librosa and torch.hann_window(..., periodic=False)).
_HANN_WINDOW: npt.NDArray[np.float32] = np.hanning(_STFT_N_FFT).astype(np.float32)
# Periodic Hann window for MelSpectrogram onset strength (matches torchaudio MelSpectrogram default).
_HANN_WINDOW_PERIODIC: npt.NDArray[np.float32] = (
    0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(_STFT_N_FFT, dtype=np.float64) / _STFT_N_FFT)
).astype(np.float32)

_CHROMA_SR = 22050  # filterbank-baked sample rate — must match audio SR
_CONTRAST_N_BANDS = 6
_CONTRAST_FMIN = 200.0
_CONTRAST_QUANTILE = 0.02
_ROUGHNESS_CONTRAST_MAX_DB = 80.0  # rough physical ceiling for spectral contrast range in dB
_ROUGHNESS_CONTRAST_WEIGHT = 0.6  # weighting of contrast-derived component
_ROUGHNESS_FLATNESS_WEIGHT = 0.4  # weighting of flatness-derived component


def _build_chroma_filterbank(
    sr: int,
    n_fft: int,
    n_chroma: int = 12,
    tuning: float = 0.0,
    ctroct: float = 5.0,
    octwidth: float = 2.0,
) -> npt.NDArray[np.float32]:
    """Pure-NumPy bit-exact equivalent of librosa.filters.chroma (zero librosa/scipy/numba)."""
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr, n_fft, endpoint=False)[1:]
    a440 = 440.0 * (2.0 ** (tuning / n_chroma))
    frqbins = n_chroma * np.log2(freqs / (a440 / 16.0))
    frqbins = np.concatenate(([frqbins[0] - 1.5 * n_chroma], frqbins))
    binwidthbins = np.maximum(np.diff(frqbins, append=frqbins[-1]), 1.0)
    dist = frqbins[np.newaxis, :] - np.arange(n_chroma, dtype=np.float64)[:, np.newaxis]
    n_chroma2 = round(n_chroma / 2)
    dist = np.remainder(dist + n_chroma2 + 10 * n_chroma, n_chroma) - n_chroma2
    wts = np.exp(-0.5 * (2.0 * dist / binwidthbins[np.newaxis, :]) ** 2)
    norms = np.linalg.norm(wts, axis=0, keepdims=True)
    wts = np.divide(wts, norms, out=np.zeros_like(wts), where=norms > 0)
    wts *= np.exp(-0.5 * (((frqbins / n_chroma - ctroct) / octwidth) ** 2))[np.newaxis, :]
    wts = np.roll(wts, -3 * (n_chroma // 12), axis=0)
    return wts[:, :n_freqs].astype(np.float32)


def _build_slaney_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> npt.NDArray[np.float32]:
    """Pure-NumPy Slaney mel filterbank matching librosa.filters.mel(..., norm='slaney')."""
    if fmax is None:
        fmax = sr / 2.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def _hz_to_mel(hz: npt.NDArray[np.float64] | float) -> npt.NDArray[np.float64]:
        arr = np.asarray(hz, dtype=np.float64)
        return np.where(
            arr >= min_log_hz,
            min_log_mel + np.log(np.maximum(arr, 1e-12) / min_log_hz) / logstep,
            arr / f_sp,
        )

    def _mel_to_hz(mel: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.asarray(
            np.where(
                mel >= min_log_mel,
                min_log_hz * np.exp(logstep * (mel - min_log_mel)),
                f_sp * mel,
            ),
            dtype=np.float64,
        )

    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mel_f = _mel_to_hz(
        np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2, dtype=np.float64)
    )
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, np.newaxis] - fftfreqs[np.newaxis, :]
    lower = -ramps[:-2] / fdiff[:-1, np.newaxis]
    upper = ramps[2:] / fdiff[1:, np.newaxis]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    result: npt.NDArray[np.float32] = weights.astype(np.float32)
    return result


_CHROMA_FILTERBANK: npt.NDArray[np.float32] = _build_chroma_filterbank(
    sr=_CHROMA_SR, n_fft=_STFT_N_FFT, n_chroma=12
)


def _compute_contrast_band_masks(
    sample_rate: int, n_fft: int, n_bands: int, fmin: float
) -> list[npt.NDArray[np.bool_]]:
    """
    Return a list of boolean bin-masks, one per (n_bands+1) contrast bands.

    Band 0: [0, fmin]. Bands 1..n_bands: octave intervals starting at fmin.
    The final band extends to Nyquist regardless of fmin * 2**n_bands.

    :param sample_rate: Sample rate in Hz.
    :param n_fft: FFT length used for the source STFT.
    :param n_bands: Number of octave bands above fmin.
    :param fmin: Lowest band edge in Hz.
    """
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float32)
    masks: list[npt.NDArray[np.bool_]] = [freqs <= fmin]
    for i in range(n_bands):
        lo = fmin * (2.0**i)
        hi = fmin * (2.0 ** (i + 1)) if i < n_bands - 1 else sample_rate / 2.0
        masks.append((freqs > lo) & (freqs <= hi))
    return masks


_CONTRAST_BAND_MASKS = _compute_contrast_band_masks(
    _CHROMA_SR, _STFT_N_FFT, _CONTRAST_N_BANDS, _CONTRAST_FMIN
)

_MEL_N_MELS = 128
# Slaney-normalized mel filterbank matching torchaudio.transforms.MelSpectrogram(..., norm="slaney", mel_scale="slaney")
_MEL_FILTERBANK: npt.NDArray[np.float32] = _build_slaney_mel_filterbank(
    sr=_CHROMA_SR,
    n_fft=_STFT_N_FFT,
    n_mels=_MEL_N_MELS,
    fmin=0.0,
    fmax=_CHROMA_SR / 2.0,
)


def _stft_magnitude_np(
    audio: npt.NDArray[np.float32],
    window: npt.NDArray[np.float32],
    *,
    pad_mode: str = "reflect",
) -> npt.NDArray[np.float32]:
    """Compute magnitude STFT matching torch.stft(..., center=True, normalized=False)."""
    pad = _STFT_N_FFT // 2
    if pad_mode == "reflect":
        padded = np.pad(audio, (pad, pad), mode="reflect")
    else:
        padded = np.pad(audio, (pad, pad), mode="constant", constant_values=0.0)
    frames = np.lib.stride_tricks.sliding_window_view(padded, _STFT_N_FFT)[::_STFT_HOP]
    windowed = frames * window
    spec = np.fft.rfft(windowed, axis=1)
    return np.abs(spec).T.astype(np.float32)


@dataclass
class BlockFeatures:
    """Per-block feature arrays accumulated across 10-second blocks."""

    chroma_frames: list[np.ndarray] = field(default_factory=list)
    contrast_frames: list[np.ndarray] = field(default_factory=list)
    centroid_frames: list[np.ndarray] = field(default_factory=list)
    flatness_frames: list[np.ndarray] = field(default_factory=list)
    rms_frames: list[np.ndarray] = field(default_factory=list)
    onset_env_frames: list[np.ndarray] = field(default_factory=list)


MIN_BLOCK_SAMPLES: int = 4096


def extract_block_features(audio: np.ndarray, sample_rate: int) -> BlockFeatures | None:
    """
    Extract per-frame features from a single audio block, or None if too short.

    :param audio: Mono float32 audio samples for this block.
    :param sample_rate: Sample rate in Hz. Must equal ``_CHROMA_SR`` (22050) — the filterbanks
        are baked at this rate. Use soxr to resample before calling if needed.
    """
    assert sample_rate == _CHROMA_SR, (
        f"extract_block_features requires sample_rate={_CHROMA_SR} "
        f"(filterbanks baked at this rate); got {sample_rate}"
    )
    if len(audio) < MIN_BLOCK_SAMPLES:
        return None
    bf = BlockFeatures()

    audio_f32 = np.asarray(audio, dtype=np.float32)
    stft_mag = _stft_magnitude_np(audio_f32, _HANN_WINDOW, pad_mode="reflect")
    stft_power = stft_mag * stft_mag

    bf.chroma_frames.append(_chroma_stft_np(stft_power))
    bf.contrast_frames.append(_spectral_contrast_np(stft_mag))
    bf.centroid_frames.append(_spectral_centroid_np(stft_mag, sample_rate))
    bf.flatness_frames.append(_spectral_flatness_np(stft_mag))
    bf.rms_frames.append(_rms_np(audio_f32))
    bf.onset_env_frames.append(_onset_strength_np(audio_f32))

    return bf


def _chroma_stft_np(power: npt.NDArray[np.float32]) -> np.ndarray:
    """Numpy chroma_stft equivalent to librosa.feature.chroma_stft(S=power)."""
    raw = _CHROMA_FILTERBANK @ power
    col_max = np.maximum(np.abs(raw).max(axis=0, keepdims=True), np.float32(1e-10))
    return np.asarray(raw / col_max, dtype=np.float32)


def _spectral_contrast_np(mag: npt.NDArray[np.float32]) -> np.ndarray:
    """Numpy spectral_contrast matching librosa defaults (n_bands=6, quantile=0.02)."""
    n_bands = _CONTRAST_N_BANDS
    n_frames = mag.shape[1]
    result = np.zeros((n_bands + 1, n_frames), dtype=np.float32)

    for band_idx, mask in enumerate(_CONTRAST_BAND_MASKS):
        band = mag[mask]
        n = band.shape[0]
        if n == 0:
            continue
        k = max(1, int(np.ceil(_CONTRAST_QUANTILE * n)))
        if k >= n:
            peak_mean = band.mean(axis=0)
            valley_mean = peak_mean
        else:
            peak_vals = np.partition(band, n - k, axis=0)[n - k :]
            valley_vals = np.partition(band, k - 1, axis=0)[:k]
            peak_mean = peak_vals.mean(axis=0)
            valley_mean = valley_vals.mean(axis=0)
        result[band_idx] = 10.0 * (
            np.log10(np.maximum(peak_mean, np.float32(1e-10)))
            - np.log10(np.maximum(valley_mean, np.float32(1e-10)))
        )
    return result


def _onset_strength_np(audio: npt.NDArray[np.float32]) -> np.ndarray:
    """Numpy onset strength envelope matching librosa.onset.onset_strength defaults."""
    mag = _stft_magnitude_np(audio, _HANN_WINDOW_PERIODIC, pad_mode="constant")
    mel = _MEL_FILTERBANK @ (mag * mag)
    ref = max(float(mel.max()), 1e-10)
    mel_db = 10.0 * np.log10(np.maximum(mel, 1e-10 * ref) / ref)
    mel_db = np.maximum(mel_db, float(mel_db.max()) - 80.0)
    diff = np.diff(mel_db, axis=-1)
    rectified = np.maximum(diff, 0.0)
    return np.asarray(rectified.mean(axis=0), dtype=np.float32)


def _spectral_centroid_np(mag: npt.NDArray[np.float32], sample_rate: int) -> np.ndarray:
    """Per-frame spectral centroid (Hz), shape (1, n_frames) matching librosa."""
    n_freqs = mag.shape[0]
    freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float32)[:, np.newaxis]
    weighted = (freqs * mag).sum(axis=0)
    total = mag.sum(axis=0)
    centroid = np.where(total > 0, weighted / np.where(total > 0, total, 1.0), 0.0)
    return np.asarray(centroid[np.newaxis, :], dtype=np.float32)


def _spectral_flatness_np(mag: npt.NDArray[np.float32]) -> np.ndarray:
    """Per-frame spectral flatness (geom/arith mean), shape (1, n_frames)."""
    power = np.maximum(mag * mag, np.float32(1e-10))
    geom_mean = np.exp(np.log(power).mean(axis=0))
    arith_mean = power.mean(axis=0)
    flatness = geom_mean / arith_mean
    return np.asarray(flatness[np.newaxis, :], dtype=np.float32)


def _rms_np(audio: npt.NDArray[np.float32]) -> np.ndarray:
    """Per-frame RMS, shape (1, n_frames), matching librosa.feature.rms defaults."""
    pad = _STFT_N_FFT // 2
    padded = np.pad(audio, (pad, pad), mode="constant", constant_values=0.0)
    frames = np.lib.stride_tricks.sliding_window_view(padded, _STFT_N_FFT)[::_STFT_HOP]
    rms = np.sqrt((frames * frames).mean(axis=1))
    return np.asarray(rms[np.newaxis, :], dtype=np.float32)


def merge_block_features(target: BlockFeatures, source: BlockFeatures) -> None:
    """
    Merge source block features into target (in place).

    :param target: Accumulator to merge into.
    :param source: New block features to add.
    """
    target.chroma_frames.extend(source.chroma_frames)
    target.contrast_frames.extend(source.contrast_frames)
    target.centroid_frames.extend(source.centroid_frames)
    target.flatness_frames.extend(source.flatness_frames)
    target.rms_frames.extend(source.rms_frames)
    target.onset_env_frames.extend(source.onset_env_frames)


def collapse_to_analysis(accumulated: BlockFeatures, sample_rate: int) -> AudioAnalysisData:
    """
    Collapse accumulated per-block features into a populated AudioAnalysisData.

    :param accumulated: All block features accumulated during streaming.
    :param sample_rate: Sample rate used during extraction.
    """
    onset_env = _replace_non_finite(
        np.concatenate([[0.0], np.concatenate(accumulated.onset_env_frames)])
    )
    chroma = _replace_non_finite(np.concatenate(accumulated.chroma_frames, axis=1))
    rms = _replace_non_finite(np.concatenate(accumulated.rms_frames, axis=1).squeeze())
    centroid = _replace_non_finite(np.concatenate(accumulated.centroid_frames, axis=1).squeeze())
    contrast = _replace_non_finite(np.concatenate(accumulated.contrast_frames, axis=1))
    flatness = _replace_non_finite(np.concatenate(accumulated.flatness_frames, axis=1).squeeze())

    energy = _derive_energy(rms)
    loudness_integrated, loudness_range = _derive_loudness(rms)
    brightness = _derive_brightness(centroid, sample_rate)
    harmonic_complexity = _derive_harmonic_complexity(chroma)
    roughness = _derive_roughness(contrast, flatness)
    rhythmic_regularity = _derive_rhythmic_regularity(onset_env, sample_rate)
    rms_energy_series = _derive_rms_energy_series(rms)
    spectral_centroid_series = _derive_spectral_centroid_series(centroid, rms_energy_series)

    return AudioAnalysisData(
        energy=energy,
        loudness_integrated=loudness_integrated,
        loudness_range=loudness_range,
        brightness=brightness,
        harmonic_complexity=harmonic_complexity,
        roughness=roughness,
        rhythmic_regularity=rhythmic_regularity,
        # the model stores plain float lists (numpy-free); convert the analysis arrays
        rms_energy=rms_energy_series.tolist(),
        spectral_centroid=spectral_centroid_series.tolist(),
    )


def _replace_non_finite(values: np.ndarray) -> np.ndarray:
    """Replace non-finite feature values with neutral zeros."""
    np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return values


def _clamp(value: float) -> float:
    """Clamp a float to [0.0, 1.0]."""
    return float(max(0.0, min(1.0, value)))


def _derive_energy(rms: np.ndarray) -> float:
    """
    Compute normalized mean RMS energy in [0, 1].

    :param rms: Per-frame RMS values (1D after squeeze).
    """
    return _clamp(float(rms.mean()))


def _derive_loudness(rms: np.ndarray) -> tuple[float, float]:
    """
    Compute RMS-based loudness approximations (NOT EBU R128).

    Returns (loudness_integrated, loudness_range) as RMS-derived proxies.
    loudness_integrated is mean RMS in dB (not gated LUFS), and loudness_range
    is the std-dev of per-frame RMS in dB (not the gated 95th-10th percentile LRA).

    :param rms: Per-frame RMS values (1D after squeeze).
    """
    rms_clipped = np.clip(rms, 1e-8, None)
    rms_db = 20.0 * np.log10(rms_clipped)
    loudness_integrated = float(rms_db.mean())
    loudness_range = float(rms_db.std())
    return loudness_integrated, loudness_range


def _derive_brightness(centroid: np.ndarray, sample_rate: int) -> float:
    """
    Compute mean spectral centroid normalized against the Nyquist frequency.

    :param centroid: Per-frame spectral centroid values in Hz (1D after squeeze).
    :param sample_rate: Sample rate in Hz.
    """
    nyquist = sample_rate / 2.0
    active_frames = centroid[centroid > 0]
    if len(active_frames) == 0:
        return 0.0
    return _clamp(float(active_frames.mean()) / nyquist)


def _derive_harmonic_complexity(chroma: np.ndarray) -> float:
    """
    Compute normalized Shannon entropy of the mean chroma vector.

    :param chroma: Concatenated chroma feature matrix (12 x N_frames).
    """
    mean_chroma = chroma.mean(axis=1).astype(np.float64)
    chroma_sum = mean_chroma.sum()
    if chroma_sum <= 0:
        return 0.0
    p = mean_chroma / chroma_sum
    p = np.clip(p, 1e-10, None)
    entropy = float(-np.sum(p * np.log(p)))
    max_entropy = float(np.log(12))  # max entropy for 12 bins is ln(12)
    return _clamp(entropy / max_entropy)


def _derive_roughness(contrast: np.ndarray, flatness: np.ndarray) -> float:
    """
    Combine spectral contrast range and spectral flatness into a roughness measure.

    :param contrast: Spectral contrast matrix (7 x N_frames).
    :param flatness: Per-frame spectral flatness values (1D after squeeze).
    """
    contrast_range = float(contrast.max() - contrast.min())
    contrast_score = _clamp(contrast_range / _ROUGHNESS_CONTRAST_MAX_DB)
    flatness_score = _clamp(float(flatness.mean()))
    return _clamp(
        _ROUGHNESS_CONTRAST_WEIGHT * contrast_score + _ROUGHNESS_FLATNESS_WEIGHT * flatness_score
    )


def _detect_onsets_np(
    onset_env: np.ndarray, sample_rate: int, hop_length: int = _STFT_HOP
) -> np.ndarray:
    """Pure-NumPy onset peak picker matching librosa.onset.onset_detect defaults."""
    env = np.asarray(onset_env, dtype=np.float64).reshape(-1)
    n = env.size
    if n < 3:
        return np.empty(0, dtype=np.int64)
    lo = float(env.min())
    hi = float(env.max())
    if hi - lo <= 1e-12:
        return np.empty(0, dtype=np.int64)
    norm = (env - lo) / (hi - lo)

    fps = sample_rate / float(hop_length)
    pre_max = int(0.03 * fps)
    post_max = int(0.00 * fps) + 1
    pre_avg = int(0.10 * fps)
    post_avg = int(0.10 * fps) + 1
    wait = int(0.03 * fps)
    delta = 0.07

    peaks: list[int] = []
    last_peak = -wait - 1
    for i in range(n):
        if i - last_peak <= wait:
            continue
        w_max_lo = max(0, i - pre_max)
        w_max_hi = min(n, i + post_max)
        if norm[i] < norm[w_max_lo:w_max_hi].max():
            continue
        w_avg_lo = max(0, i - pre_avg)
        w_avg_hi = min(n, i + post_avg)
        if norm[i] >= float(norm[w_avg_lo:w_avg_hi].mean()) + delta:
            peaks.append(i)
            last_peak = i
    return np.asarray(peaks, dtype=np.int64)


def _derive_rhythmic_regularity(onset_env: np.ndarray, sample_rate: int) -> float:
    """
    Estimate rhythmic regularity as 1 minus the normalized CV of inter-onset intervals.

    :param onset_env: Concatenated onset strength envelope.
    :param sample_rate: Sample rate in Hz.
    """
    onset_frames = _detect_onsets_np(onset_env, sample_rate)
    if len(onset_frames) < 2:
        return 0.0
    ioi = np.diff(onset_frames).astype(np.float64)
    cv = float(ioi.std() / (ioi.mean() + 1e-8))
    return _clamp(1.0 - cv)


def _derive_rms_energy_series(rms: np.ndarray) -> npt.NDArray[np.float32]:
    """
    Interpolate per-frame RMS onto fixed 1800 bins and peak-normalize.

    :param rms: Per-frame RMS values (1D after squeeze).
    """
    if len(rms) == 0:
        return np.zeros(_TIME_SERIES_BINS, dtype=np.float32)
    src_x = np.linspace(0.0, 1.0, num=len(rms))
    dst_x = np.linspace(0.0, 1.0, num=_TIME_SERIES_BINS)
    result: npt.NDArray[np.float32] = np.interp(dst_x, src_x, rms).astype(np.float32)
    peak = result.max()
    if peak > 0:
        result = result / peak
    return result


def _derive_spectral_centroid_series(
    centroid: np.ndarray, rms_energy: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """
    Interpolate per-frame centroid onto fixed 1800 bins, zeroing silent regions.

    :param centroid: Per-frame spectral centroid values in Hz (1D after squeeze).
    :param rms_energy: Normalized RMS energy series (1800 bins) used to mask silence.
    """
    if len(centroid) == 0:
        return np.zeros(_TIME_SERIES_BINS, dtype=np.float32)
    src_x = np.linspace(0.0, 1.0, num=len(centroid))
    dst_x = np.linspace(0.0, 1.0, num=_TIME_SERIES_BINS)
    result: npt.NDArray[np.float32] = np.interp(dst_x, src_x, centroid).astype(np.float32)
    result[rms_energy < _SILENCE_THRESHOLD] = 0.0
    return result
