"""Export a fine-tuned / distilled `pocket-tts` Vietnamese model into an `xn-ptts` directory.

Supports two input formats (`--weights`):
1. `runs/<run>/model.safetensors` produced automatically by `pocket-tts` during training.
2. `runs/<run>/checkpoint_XXXXXXXX.pt` training snapshot (combined with `--mimi-weights` bundle).

Produces in `--output-dir`:
- `model.safetensors`: weights remapped and verified against `xn-ptts`'s `TTSModel` & `MimiEnc`.
- `config.json`: exact `TTSConfig` JSON (`languages: ["vi"]`, `capitalize_first_letter: false`,
  `eos_threshold: -4.0`, `mimi.inner_dim: 32`, `prefix_sinks`, `cfg_null_audio_empty: true`,
  `cfg_null_text_empty: true`, and architecture dimensions inferred directly from the tensors).
- `tokenizer.json`: validated HuggingFace tokenizer matching `flow_lm.n_bins`.
- `sea_g2p.bin`: bundled binary phoneme dictionary so `xn-ptts` can run native `--lang vi`
  directly in Rust without Python.
- `default-voice.safetensors`, `voices/<speaker>.safetensors`, and `voices.jsonl` (when
  `--reference-voices` or `--voice-wav` is supplied and `pocket-tts` or `ptts` CLI is installed).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import safetensors.torch
import torch
from tokenizers import Tokenizer

logger = logging.getLogger("export_to_xn_ptts")

DROPPED_SUBSTRINGS = (
    "flow.w_s_t",
    "quantizer.vq",
    "quantizer.logvar_proj",
)


def remap_pocket_to_xn_ptts(
    tensors: dict[str, torch.Tensor],
    strip_unused: bool = True,
    dtype: torch.dtype | None = torch.float32,
) -> dict[str, torch.Tensor]:
    """Remap `pocket-tts` tensor names onto canonical `xn-ptts` names."""
    remapped: dict[str, torch.Tensor] = {}
    for key, value in tensors.items():
        if strip_unused and any(sub in key for sub in DROPPED_SUBSTRINGS):
            continue

        new_key = key
        if new_key == "flow_lm.bos_before_voice":
            new_key = "flow_lm.condition_provider.conditioners.speaker_wavs.sink"
        elif new_key == "flow_lm.conditioner.proj.weight":
            new_key = "flow_lm.conditioner.output_proj.weight"
        else:
            new_key = new_key.replace(
                "flow_lm.condition_provider.conditioners.speaker_wavs.output_proj.weight",
                "flow_lm.speaker_proj_weight",
            )
            new_key = new_key.replace(
                "flow_lm.condition_provider.conditioners.transcript_in_segment.",
                "flow_lm.conditioner.",
            )
            new_key = new_key.replace("flow_lm.backbone.", "flow_lm.transformer.")
            new_key = new_key.replace("flow_lm.flow.", "flow_lm.flow_net.")
            new_key = new_key.replace("mimi.model.", "mimi.")

        t = value.detach().cpu().contiguous()
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype)
        remapped[new_key] = t.clone()
    return remapped


def _resolve_fallback_mimi_weights(
    weights_path: Path, mimi_weights_path: Path | None
) -> Path:
    """Locate a safetensors file containing frozen `mimi.*` weights."""
    if mimi_weights_path is not None:
        return mimi_weights_path
    sibling = weights_path.parent / "model.safetensors"
    if sibling != weights_path and sibling.is_file():
        probe = safetensors.torch.load_file(str(sibling))
        if any(k.startswith("mimi.") for k in probe):
            return sibling
    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id="kyutai/pocket-tts",
            filename="languages/english/model.safetensors",
        )
        return Path(cached)
    except Exception as exc:
        raise ValueError(
            f"{weights_path} contains no `mimi.*` weights and automatic lookup from "
            "`kyutai/pocket-tts` failed; pass `--mimi-weights` pointing to `model.safetensors` "
            "from `kyutai/pocket-tts`."
        ) from exc


def load_source_tensors(
    weights_path: Path,
    mimi_weights_path: Path | None = None,
    use_ema: bool = True,
) -> dict[str, torch.Tensor]:
    """Load combined `flow_lm.*` + `mimi.*` state dict from `.safetensors` or `.pt`."""
    if weights_path.suffix == ".safetensors":
        state = safetensors.torch.load_file(str(weights_path))
        has_mimi = any(k.startswith("mimi.") for k in state)
        if not has_mimi:
            resolved_mimi = _resolve_fallback_mimi_weights(weights_path, mimi_weights_path)
            mimi_bundle = safetensors.torch.load_file(str(resolved_mimi))
            for k, v in mimi_bundle.items():
                if k.startswith("mimi."):
                    state[k] = v
        return state

    payload = torch.load(weights_path, map_location="cpu", weights_only=True)
    raw_model: dict[str, torch.Tensor] = dict(payload.get("model", payload))
    if use_ema and payload.get("ema"):
        for k, v in payload["ema"].items():
            raw_model[k] = v

    combined: dict[str, torch.Tensor] = {}
    for k, v in raw_model.items():
        if k.startswith("flow_lm.") or k.startswith("mimi."):
            combined[k] = v

    if not any(k.startswith("mimi.") for k in combined):
        resolved_mimi = _resolve_fallback_mimi_weights(weights_path, mimi_weights_path)
        mimi_bundle = safetensors.torch.load_file(str(resolved_mimi))
        for k, v in mimi_bundle.items():
            if k.startswith("mimi."):
                combined[k] = v

    return combined


def infer_xn_ptts_config(
    remapped: dict[str, torch.Tensor],
    vocab_size: int | None = None,
    languages: list[str] | None = None,
    eos_threshold: float = -1.5,
    max_fit_tokens: int | None = 50,
    lsd_decode_steps: int = 1,
    audio_prompt_min_duration: float = 1.0,
    audio_prompt_max_duration: float = 10.0,
) -> dict[str, Any]:
    """Infer exact `xn-ptts` `TTSConfig` dictionary from remapped checkpoint tensors."""
    required = (
        "flow_lm.conditioner.embed.weight",
        "flow_lm.input_linear.weight",
        "flow_lm.out_norm.weight",
        "flow_lm.out_eos.weight",
        "flow_lm.emb_mean",
        "flow_lm.emb_std",
        "flow_lm.bos_emb",
        "flow_lm.flow_net.input_proj.weight",
        "flow_lm.flow_net.cond_embed.weight",
        "mimi.quantizer.output_proj.weight",
    )
    missing = [k for k in required if k not in remapped]
    if missing:
        raise ValueError(f"Checkpoint is missing required xn-ptts tensors: {missing}")

    # Warn/fail if user accidentally trained/exported against zeroed encoder weights
    enc_probe = remapped.get("mimi.encoder.model.0.conv.weight")
    if enc_probe is not None and float(enc_probe.abs().max().item()) == 0.0:
        raise ValueError(
            "Detected all-zero `mimi.encoder.*` weights (from `pocket-tts-without-voice-cloning`!). "
            "Use the gated `kyutai/pocket-tts` checkpoint so MimiEncoder is non-zero."
        )

    embed_rows, lut_dim = remapped["flow_lm.conditioner.embed.weight"].shape
    has_learnt_padding = "flow_lm.conditioner.learnt_padding" in remapped
    n_bins = embed_rows - 1
    if vocab_size is not None and vocab_size != n_bins:
        raise ValueError(
            f"Tokenizer vocab_size ({vocab_size}) != embed.weight n_bins ({n_bins}; "
            f"embed.weight shape={list(remapped['flow_lm.conditioner.embed.weight'].shape)})"
        )

    d_model, ldim = remapped["flow_lm.input_linear.weight"].shape
    layer_indices = {
        int(m.group(1))
        for k in remapped
        if (m := re.match(r"^flow_lm\.transformer\.layers\.(\d+)\.", k))
    }
    if not layer_indices:
        raise ValueError("No `flow_lm.transformer.layers.*` tensors found in checkpoint")
    num_layers = max(layer_indices) + 1

    dim_feedforward = int(remapped["flow_lm.transformer.layers.0.linear1.weight"].shape[0])
    attn_out_shape = remapped["flow_lm.transformer.layers.0.self_attn.out_proj.weight"].shape
    attn_dim = int(attn_out_shape[1])
    in_proj_rows = int(remapped["flow_lm.transformer.layers.0.self_attn.in_proj.weight"].shape[0])

    # Standard head_dim is 64 on pocket-tts (d_model=1024 -> 16 heads; d_model=512 -> 8 heads)
    head_dim = 64 if attn_dim % 64 == 0 else max(32, attn_dim // 8)
    num_heads = attn_dim // head_dim
    kv_dim = (in_proj_rows - attn_dim) // 2
    num_kv_heads = kv_dim // head_dim

    flow_dim = int(remapped["flow_lm.flow_net.cond_embed.weight"].shape[0])
    flow_blocks = {
        int(m.group(1))
        for k in remapped
        if (m := re.match(r"^flow_lm\.flow_net\.res_blocks\.(\d+)\.", k))
    }
    flow_depth = max(flow_blocks) + 1 if flow_blocks else 6
    time_embeds = {
        int(m.group(1))
        for k in remapped
        if (m := re.match(r"^flow_lm\.flow_net\.time_embed\.(\d+)\.", k))
    }
    flow_type = "lsd" if len(time_embeds) == 2 else "pointwise"

    z_proj = remapped.get("flow_lm.z_proj.weight")
    z_dim = int(z_proj.shape[0]) if z_proj is not None else None

    q_out_dim, q_in_dim = remapped["mimi.quantizer.output_proj.weight"].shape[:2]
    ds_weight = remapped.get("mimi.downsample.conv.conv.weight")
    inner_dim = int(ds_weight.shape[0]) if ds_weight is not None else int(q_in_dim)
    if "flow_lm.speaker_proj_weight" in remapped:
        spk_d, spk_in = remapped["flow_lm.speaker_proj_weight"].shape
        if spk_d != d_model or spk_in != inner_dim:
            raise ValueError(
                f"speaker_proj_weight shape {[spk_d, spk_in]} does not match "
                f"[d_model={d_model}, inner_dim={inner_dim}]"
            )

    mimi_tf_layers = {
        int(m.group(1))
        for k in remapped
        if (m := re.match(r"^mimi\.decoder_transformer\.transformer\.layers\.(\d+)\.", k))
    }
    mimi_num_layers = max(mimi_tf_layers) + 1 if mimi_tf_layers else 2
    mimi_ff = int(
        remapped.get(
            "mimi.decoder_transformer.transformer.layers.0.linear1.weight",
            torch.empty((2048, 512)),
        ).shape[0]
    )
    mimi_d_model = int(
        remapped.get(
            "mimi.decoder_transformer.transformer.layers.0.linear1.weight",
            torch.empty((2048, 512)),
        ).shape[1]
    )

    flow_lm_cfg: dict[str, Any] = {
        "d_model": d_model,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "dim_feedforward": dim_feedforward,
        "max_period": 10000.0,
        "n_bins": n_bins,
        "lut_dim": lut_dim,
        "flow_dim": flow_dim,
        "flow_depth": flow_depth,
        "ldim": ldim,
        "flow_type": flow_type,
        "time_rms_norm": "rms_var",
        "gelu": "tanh",
    }
    if z_dim is not None:
        flow_lm_cfg["z_dim"] = z_dim
    if attn_dim != d_model:
        flow_lm_cfg["attn_dim"] = attn_dim
    if num_kv_heads != num_heads:
        flow_lm_cfg["num_kv_heads"] = num_kv_heads

    has_speaker_sink = "flow_lm.condition_provider.conditioners.speaker_wavs.sink" in remapped
    has_speaker_dropped = (
        "flow_lm.condition_provider.conditioners.speaker_wavs.sink_dropped" in remapped
    )
    prefix_sinks: dict[str, Any] = {}
    if has_speaker_sink:
        prefix_sinks["speaker_wavs"] = {"dropped_token": has_speaker_dropped}

    cfg: dict[str, Any] = {
        "languages": languages or ["vi"],
        "capitalize_first_letter": False,
        "flow_lm": flow_lm_cfg,
        "mimi": {
            "channels": 1,
            "sample_rate": 24000,
            "frame_rate": 12.5,
            "dimension": int(q_out_dim),
            "inner_dim": inner_dim,
            "quantizer_dimension": int(q_in_dim),
            "quantizer_output_dimension": int(q_out_dim),
            "n_filters": 64,
            "n_residual_layers": 1,
            "ratios": [6, 5, 4],
            "kernel_size": 7,
            "last_kernel_size": 3,
            "residual_kernel_size": 3,
            "dilation_base": 2,
            "compress": 2,
            "transformer_d_model": mimi_d_model,
            "transformer_num_heads": max(1, mimi_d_model // 64),
            "transformer_num_layers": mimi_num_layers,
            "transformer_layer_scale": 0.01,
            "transformer_context": 250,
            "transformer_max_period": 10000.0,
            "transformer_dim_feedforward": mimi_ff,
            "downsample_channel_wise": False,
            "gelu": "tanh",
        },
        "lsd_decode_steps": lsd_decode_steps,
        "eos_threshold": eos_threshold,
        "model_id": None,
        "audio_prompt_min_duration": audio_prompt_min_duration,
        "audio_prompt_max_duration": audio_prompt_max_duration,
        "cfg_null_audio_empty": True,
        "cfg_null_text_empty": not has_learnt_padding,
        "speaker_mimi": None,
        "conditioners": [],
        "fuser": None,
        "voices": [],
    }
    if prefix_sinks:
        cfg["prefix_sinks"] = prefix_sinks
    if max_fit_tokens is not None and max_fit_tokens > 0:
        cfg["max_fit_tokens"] = int(max_fit_tokens)
    return cfg


def _sanitize_voice_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned.strip("._-") or "voice"


def export_speaker_voices_with_pocket_mimi(
    remapped: dict[str, torch.Tensor],
    reference_voices_json: Path,
    output_dir: Path,
    device: str = "cpu",
) -> list[str]:
    """Encode speaker WAVs from `reference_voices.json` into `voices/<spk>.safetensors` + `default-voice.safetensors`."""
    if "flow_lm.speaker_proj_weight" not in remapped:
        logger.warning("No speaker_proj_weight in checkpoint; skipping voice extraction")
        return []

    try:
        import soundfile as sf
        from pocket_tts.models.mimi import build_mimi
        from pocket_tts.utils.config import load_config
    except ImportError:
        logger.info(
            "pocket_tts not installed in current Python env; use `cargo run --release -p ptts "
            "--example create_voice --features audio` to encode speaker WAVs on the host."
        )
        return []

    ref_data = json.loads(reference_voices_json.read_text(encoding="utf-8"))
    speakers: dict[str, dict[str, Any]] = ref_data.get("speakers", {})
    default_spk: str | None = ref_data.get("default_speaker")
    if not speakers:
        return []

    import pocket_tts

    pkg_cfg = Path(pocket_tts.__file__).parent / "config" / "english.yaml"
    p_cfg = load_config(pkg_cfg)
    mimi = build_mimi(p_cfg.mimi)

    # Restore exact mimi weights from our checkpoint
    mimi_sd = {k.removeprefix("mimi."): v for k, v in remapped.items() if k.startswith("mimi.")}
    mimi.load_state_dict(mimi_sd, strict=False)
    dev = torch.device(device)
    mimi = mimi.to(dev).eval()
    speaker_proj = remapped["flow_lm.speaker_proj_weight"].to(dev).float()  # [d_model, inner_dim]

    voices_dir = output_dir / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    catalog_lines: list[str] = []
    exported_names: list[str] = []

    for spk_id, info in sorted(speakers.items()):
        wav_path = Path(info["path"])
        if not wav_path.is_file():
            logger.warning("Reference WAV missing for speaker %s: %s", spk_id, wav_path)
            continue

        audio_np, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = audio_np.mean(axis=1)
        if sr != 24000:
            import scipy.signal
            from math import gcd

            g = gcd(int(sr), 24000)
            mono = scipy.signal.resample_poly(mono, 24000 // g, int(sr) // g).astype("float32")

        max_samples = 24000 * 10
        mono = mono[:max_samples]
        wav_t = torch.from_numpy(mono).view(1, 1, -1).to(dev)
        in_dim = int(speaker_proj.shape[1])
        with torch.no_grad():
            latents = mimi.encode_to_latent(wav_t)
            if latents.ndim == 3 and latents.shape[-1] != in_dim and latents.shape[1] == in_dim:
                latents = latents.transpose(1, 2)
            emb = torch.matmul(latents.contiguous().float(), speaker_proj.t())
            emb_cpu = emb.cpu().contiguous()  # [1, T, d_model]

        safe_name = _sanitize_voice_name(spk_id)
        out_file = voices_dir / f"{safe_name}.safetensors"
        safetensors.torch.save_file({"emb": emb_cpu}, str(out_file))
        exported_names.append(safe_name)
        catalog_lines.append(
            json.dumps(
                {
                    "name": safe_name,
                    "filename": f"voices/{safe_name}.safetensors",
                    "language": "vi",
                },
                ensure_ascii=False,
            )
        )

        if spk_id == default_spk or (default_spk is None and len(exported_names) == 1):
            shutil.copy2(out_file, output_dir / "default-voice.safetensors")

    if exported_names and not (output_dir / "default-voice.safetensors").exists():
        shutil.copy2(
            voices_dir / f"{exported_names[0]}.safetensors",
            output_dir / "default-voice.safetensors",
        )

    if catalog_lines:
        (output_dir / "voices.jsonl").write_text(
            "\n".join(catalog_lines) + "\n", encoding="utf-8"
        )
    logger.info("Exported %d speaker voices into %s", len(exported_names), voices_dir)
    return exported_names


def _bundle_sea_g2p_dict(output_dir: Path, explicit_dict: Path | None = None) -> Path | None:
    """Copy `sea_g2p.bin` into `output_dir` so native Rust `ptts --lang vi` works standalone."""
    src: Path | None = explicit_dict
    if src is None:
        try:
            import sea_g2p

            cand = Path(sea_g2p.__file__).with_name("sea_g2p.bin")
            if cand.is_file():
                src = cand
        except ImportError:
            src = None

    if src is None or not src.is_file():
        logger.warning("sea_g2p.bin not found; skipping bundling into %s", output_dir)
        return None

    dst = output_dir / "sea_g2p.bin"
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    logger.info("Bundled sea_g2p.bin into %s", dst)
    return dst


def export_checkpoint(
    weights_path: Path,
    tokenizer_json_path: Path,
    output_dir: Path,
    mimi_weights_path: Path | None = None,
    reference_voices_json: Path | None = None,
    eos_threshold: float = -1.5,
    max_fit_tokens: int | None = 50,
    lsd_decode_steps: int = 1,
    quantize_gguf: str | None = None,
    no_mimi_encoder_in_gguf: bool = True,
    bundle_sea_g2p_dict: bool = False,
    sea_g2p_dict_path: Path | None = None,
) -> Path:
    """Export a full `xn-ptts` model directory and return `output_dir`."""
    if not tokenizer_json_path.is_file():
        raise FileNotFoundError(f"tokenizer.json not found: {tokenizer_json_path}")

    tok = Tokenizer.from_file(str(tokenizer_json_path))
    vocab_size = tok.get_vocab_size()

    raw_tensors = load_source_tensors(weights_path, mimi_weights_path=mimi_weights_path)
    remapped = remap_pocket_to_xn_ptts(raw_tensors, strip_unused=True, dtype=torch.float32)
    config = infer_xn_ptts_config(
        remapped,
        vocab_size=vocab_size,
        languages=["vi"],
        eos_threshold=eos_threshold,
        max_fit_tokens=max_fit_tokens,
        lsd_decode_steps=lsd_decode_steps,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    safetensors_out = output_dir / "model.safetensors"
    del raw_tensors
    tmp_st = safetensors_out.with_suffix(".safetensors.tmp")
    safetensors.torch.save_file(remapped, str(tmp_st))
    tmp_st.replace(safetensors_out)

    config_out = output_dir / "config.json"
    config_out.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    tok_out = output_dir / "tokenizer.json"
    if tokenizer_json_path.resolve() != tok_out.resolve():
        shutil.copy2(tokenizer_json_path, tok_out)

    if bundle_sea_g2p_dict or sea_g2p_dict_path is not None:
        _bundle_sea_g2p_dict(output_dir, explicit_dict=sea_g2p_dict_path)

    if reference_voices_json and reference_voices_json.is_file():
        export_speaker_voices_with_pocket_mimi(remapped, reference_voices_json, output_dir)

    if quantize_gguf:
        gguf_name = "model.q8.gguf" if quantize_gguf in ("q8", "q8_0") else f"model.{quantize_gguf}.gguf"
        gguf_out = output_dir / gguf_name
        cmd = [
            "cargo",
            "run",
            "--release",
            "-p",
            "ptts",
            "--example",
            "quantize",
            "--",
            str(safetensors_out),
            str(gguf_out),
            "--quant",
            quantize_gguf,
            "--force-bf16",
        ]
        if no_mimi_encoder_in_gguf:
            cmd.append("--no-mimi-encoder")
        logger.info("Running GGUF quantization: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)

    logger.info(
        "Successfully exported xn-ptts Vietnamese model to %s (layers=%d, d_model=%d, n_bins=%d)",
        output_dir,
        config["flow_lm"]["num_layers"],
        config["flow_lm"]["d_model"],
        config["flow_lm"]["n_bins"],
    )
    return output_dir


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s %(levelname)s %(name)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to `runs/.../model.safetensors` or `runs/.../checkpoint_XXXXXXXX.pt`",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/tokenizer.json"),
        help="Path to HuggingFace `tokenizer.json` trained on Vietnamese IPA",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("my_vi_model"),
        help="Destination `xn-ptts` model directory",
    )
    parser.add_argument(
        "--mimi-weights",
        type=Path,
        default=None,
        help="Optional `model.safetensors` holding frozen `mimi.*` weights when exporting from `.pt`",
    )
    parser.add_argument(
        "--reference-voices",
        type=Path,
        default=Path("data/reference_voices.json"),
        help="Optional `reference_voices.json` from `prepare_dataset.py` to export speaker voices",
    )
    parser.add_argument(
        "--eos-threshold",
        type=float,
        default=-1.5,
        help="EOS logit threshold (-1.5 recommended for fine-tuned LSD models to prevent comma cutoffs)",
    )
    parser.add_argument(
        "--max-fit-tokens",
        type=int,
        default=50,
        help="Auto-split single long sentences at clause marks (`,`, `;`, `:`) above this token count",
    )
    parser.add_argument("--lsd-decode-steps", type=int, default=1)
    parser.add_argument(
        "--quantize",
        type=str,
        default=None,
        help="Optional GGUF quantization format via `cargo run --example quantize` (e.g. `q8_0`)",
    )
    parser.add_argument(
        "--keep-mimi-encoder-in-gguf",
        action="store_true",
        help="Keep `mimi.encoder.*` in quantized GGUF (omitted by default to shrink GGUF size)",
    )
    parser.add_argument(
        "--no-bundle-sea-g2p-dict",
        action="store_true",
        help="Skip copying `sea_g2p.bin` into `--output-dir` (bundled by default for native `ptts --lang vi`)",
    )
    parser.add_argument(
        "--sea-g2p-dict",
        type=Path,
        default=None,
        help="Explicit path to `sea_g2p.bin` to copy into `--output-dir`",
    )
    args = parser.parse_args()

    ref_json = args.reference_voices if args.reference_voices and args.reference_voices.is_file() else None
    export_checkpoint(
        weights_path=args.weights,
        tokenizer_json_path=args.tokenizer,
        output_dir=args.output_dir,
        mimi_weights_path=args.mimi_weights,
        reference_voices_json=ref_json,
        eos_threshold=args.eos_threshold,
        max_fit_tokens=args.max_fit_tokens,
        lsd_decode_steps=args.lsd_decode_steps,
        quantize_gguf=args.quantize,
        no_mimi_encoder_in_gguf=not args.keep_mimi_encoder_in_gguf,
        bundle_sea_g2p_dict=not args.no_bundle_sea_g2p_dict,
        sea_g2p_dict_path=args.sea_g2p_dict,
    )


if __name__ == "__main__":
    main()
