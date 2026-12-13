"""
One-shot PyTorch -> ONNX model exporters for Music Assistant Lite.

Bundled models (FireRed AED, S-KEY VQT/ChromaNet) are pre-exported into
``music_assistant/providers/smart_fades/resources/*.onnx``.
Downloaded models (Beat This! ``small0`` and CLAP 2023 audio encoder) are
exported once into ``<cache_dir>/onnx/`` inside a short-lived helper subprocess
so neither the main server nor steady-state ONNX inference workers ever import
PyTorch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# ruff: noqa: PLC0415


def export_firered_onnx(out_path: Path) -> None:
    """Export the bundled FireRed AED PyTorch model to ONNX."""
    import torch

    from music_assistant.providers.smart_fades.vocal_activity import (
        load_firered_torch_components,
    )

    model, _, _ = load_firered_torch_components("cpu")
    dummy = torch.randn(1, 250, 80, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    torch.onnx.export(
        model,
        (dummy,),
        str(tmp_path),
        input_names=["features"],
        output_names=["probabilities"],
        dynamic_axes={"features": {1: "frames"}, "probabilities": {1: "frames"}},
        opset_version=18,
        dynamo=False,
    )
    tmp_path.replace(out_path)


def export_skey_onnx(vqt_path: Path, chromanet_path: Path) -> None:
    """Export the bundled S-KEY VQT and ChromaNet PyTorch models to ONNX."""
    import torch

    from music_assistant.providers.smart_fades.resources.skey_model import (
        load_skey_components,
    )

    vqt, chromanet, _ = load_skey_components("cpu")

    def dyn_layer_norm(x: Any, _shape: Any) -> Any:
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        var = ((x - mean) ** 2).mean(dim=(1, 2, 3), keepdim=True)
        return (x - mean) / torch.sqrt(var + 1e-5)

    class _MeanTimePool(torch.nn.Module):
        def forward(self, x: Any) -> Any:
            return x.mean(dim=-1, keepdim=True)

    for blk in chromanet.convnext_blocks:
        blk.norm = dyn_layer_norm  # type: ignore[assignment]
    for blk in chromanet.time_downsampling_blocks:
        blk.norm = dyn_layer_norm  # type: ignore[assignment]
    chromanet.global_average_pool = _MeanTimePool()  # type: ignore[assignment]

    chromanet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cn = chromanet_path.with_name(f"{chromanet_path.name}.{os.getpid()}.tmp")
    dummy_cn = torch.randn(1, 1, 84, 512, dtype=torch.float32)
    torch.onnx.export(
        chromanet,
        (dummy_cn,),
        str(tmp_cn),
        input_names=["vqt"],
        output_names=["probs"],
        dynamic_axes={"vqt": {3: "time"}},
        opset_version=18,
        dynamo=False,
    )
    tmp_cn.replace(chromanet_path)

    vqt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_vqt = vqt_path.with_name(f"{vqt_path.name}.{os.getpid()}.tmp")
    dummy_wav = torch.randn(1, 22050 * 5, dtype=torch.float32)
    torch.onnx.export(
        vqt,
        (dummy_wav,),
        str(tmp_vqt),
        input_names=["audio"],
        output_names=["vqt"],
        dynamic_axes={"audio": {1: "samples"}, "vqt": {3: "time"}},
        opset_version=18,
        dynamo=False,
    )
    tmp_vqt.replace(vqt_path)


def export_beat_this_onnx(out_path: Path, checkpoint: str = "small0") -> None:
    """Download (if needed) and export Beat This! to ONNX."""
    import torch
    from beat_this.inference import Spect2Frames

    bt = Spect2Frames(checkpoint_path=checkpoint, device="cpu")
    model = bt.model
    model.eval()

    class _BeatThisWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.inner(x)
            return out["beat"], out["downbeat"]

    wrapper = _BeatThisWrapper(model)
    dummy = torch.randn(1, 1500, 128, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(tmp_path),
        input_names=["spect"],
        output_names=["beat", "downbeat"],
        dynamic_axes={
            "spect": {1: "frames"},
            "beat": {1: "frames"},
            "downbeat": {1: "frames"},
        },
        opset_version=18,
        dynamo=False,
    )
    tmp_path.replace(out_path)


def export_clap_2023_onnx(out_path: Path, meta_path: Path) -> None:
    """Download (if needed) and export CLAP 2023 audio encoder to ONNX + metadata JSON."""
    import torch

    from music_assistant.providers.sonic_analysis.vendored_clap import CLAP

    wrapper = CLAP(version="2023", use_cuda=False, text_enabled=False)
    audio_encoder = wrapper.clap.audio_encoder
    audio_encoder.eval()
    logit_scale_exp = float(wrapper.clap.logit_scale.exp().item())
    sampling_rate = int(wrapper.args.sampling_rate)
    duration = int(wrapper.args.duration)

    class _ClapAudioOnly(torch.nn.Module):
        def __init__(self, enc: torch.nn.Module) -> None:
            super().__init__()
            self.enc = enc

        def forward(self, audio: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = self.enc(audio)[0]
            return out

    model = _ClapAudioOnly(audio_encoder)
    dummy = torch.randn(1, duration * sampling_rate, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    torch.onnx.export(
        model,
        (dummy,),
        str(tmp_path),
        input_names=["audio"],
        output_names=["embedding"],
        opset_version=18,
        dynamo=False,
    )
    tmp_path.replace(out_path)
    meta_path.write_text(
        json.dumps(
            {
                "sampling_rate": sampling_rate,
                "duration": duration,
                "logit_scale_exp": logit_scale_exp,
            },
            indent=2,
        )
    )


def main() -> None:
    """CLI entrypoint used by workers for one-shot ONNX export in an isolated process."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="model", required=True)

    p_bt = sub.add_parser("beat_this")
    p_bt.add_argument("--out", type=Path, required=True)
    p_bt.add_argument("--checkpoint", default="small0")

    p_clap = sub.add_parser("clap_2023")
    p_clap.add_argument("--out", type=Path, required=True)
    p_clap.add_argument("--meta", type=Path, required=True)

    args = parser.parse_args()
    if args.model == "beat_this":
        export_beat_this_onnx(args.out, args.checkpoint)
    elif args.model == "clap_2023":
        export_clap_2023_onnx(args.out, args.meta)
    else:
        sys.exit(2)


if __name__ == "__main__":
    main()
