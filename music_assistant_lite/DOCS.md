# Music Assistant Lite

Low-RAM fork of Music Assistant Server featuring:

- **ONNX Runtime inference** replacing PyTorch for CLAP 2023, Beat This!, S-KEY, and FireRed AED.
- **Short-lived ML worker subprocesses** that exit when idle so the OS reclaims 100% of ML memory.
- **Pure-NumPy audio feature extraction** in the main process (zero `torch`, `torchaudio`, or `librosa` loaded in the main server process).
- **Tuned `jemalloc` (`narenas:2`, 1s decay)**, capped thread pools, and right-sized SQLite page/mmap caches.

## Options

- `log_level`: Logging verbosity (`debug`, `info`, `warning`, `error`).
- `safe_mode`: Start in safe mode without loading optional providers.

## ML models

The CLAP 2023 audio encoder and Beat This! are exported to ONNX when the image is
built and shipped in `/app/onnx-models` (`MA_ONNX_MODELS_DIR`). The running server
never downloads a PyTorch checkpoint or imports torch. Sonic Analysis and Smart Fades
run their inference in short-lived worker processes that exit when idle.

## Moving from Music Assistant (BETA)

This is a separate app with its own `/data`. Stop the original app, copy its data
directory into this app's data directory, then start this app. Never run both at
once: they share the host network ports and the SQLite databases are opened in
exclusive mode.
