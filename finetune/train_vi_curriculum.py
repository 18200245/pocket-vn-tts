"""Three-phase anti-overfitting curriculum trainer for Vietnamese Pocket-TTS (4h-50h datasets).

Why a multi-phase curriculum eliminates word repetition and word skipping on small (e.g. 4h) datasets:
1. Phase 1 (Embedding Alignment Warmup, ~500 steps):
   With `reset_text_embedding: true`, `flow_lm.conditioner.embed.weight` starts from random noise.
   Updating the 6-layer (or 24-layer) Transformer attention projections at `muon_lr = 0.005` from
   step 0 causes severe representation shock that wrecks pretrained monotonic attention heads.
   Phase 1 keeps `freeze_head: true` and `muon_lr: 2e-5` (near-frozen backbone) while AdamW
   (`lr: 5e-4`) rapidly aligns the new syllable-level Vietnamese IPA embeddings and `out_eos` into
   the pretrained acoustic latent geometry (`stats_ema_steps: 0`).
2. Phase 2 (Gentle Joint Fine-Tuning + Best-Valid Checkpointing, ~2,400 steps for 4h):
   Unfreezes the backbone at `muon_lr: 5e-4` (10x gentler than scratch `0.005`) with `lr: 1e-4`,
   `flow_batch_multiplier: 4`, `text_dropout: 0.15`, `voice_dropout: 0.15` (so both conditional
   and unconditional null branches stay in-distribution), and automatically snapshots
   `best_valid_model.safetensors` at the lowest validation loss before overfitting begins.
3. Phase 3 (Optional Self-CFG Guidance Baking, ~800 steps):
   Runs `pocket-tts` latent CFG distillation (`distill_cfg_coef: 1.5`, `text_dropout: 0.0`,
   `voice_dropout: 0.0`) from `phase2/best_valid_model.safetensors` onto itself, baking crisp
   guided text adherence directly into the 6-layer model so `xn-ptts` runs single-pass inference
   (`cfg_coef = 1.0`, 2x faster on CPU) without null-branch drift.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import safetensors.torch
import torch
import yaml

logger = logging.getLogger("train_vi_curriculum")

RE_VALID_LINE = re.compile(r"valid\s*@\s*step\s*(\d+)\s*:\s*(\{.*\})")
RE_SAVED_CKPT = re.compile(r"saved\s+(.+?checkpoint_(\d+)\.pt)")
RE_EXPORTED_ST = re.compile(r"exported pocket-tts weights to\s+(\S+\.safetensors)")


def _is_flow_lm_weight_key(key: str) -> bool:
    """Return True only for `FlowLMModel` parameter keys (excluding `TrainableTTS.flow.*` loss nets)."""
    if key.startswith(("flow.", "flow_lm.flow.")):
        return False
    return key.startswith("flow_lm.")


def build_merged_pocket_safetensors(
    ckpt_pt_path: Path,
    mimi_source_safetensors: Path,
    out_safetensors_path: Path,
    use_ema: bool = True,
) -> None:
    """Merge EMA `flow_lm.*` weights from `checkpoint_XXXXXXXX.pt` with `mimi.*` into a `.safetensors`."""
    payload = torch.load(ckpt_pt_path, map_location="cpu", weights_only=True)
    flow_state: dict[str, torch.Tensor] = {}
    raw_model = payload.get("model", payload)
    for k, v in raw_model.items():
        if isinstance(v, torch.Tensor) and _is_flow_lm_weight_key(k):
            flow_state[k] = v.detach().cpu().contiguous()
    if use_ema and isinstance(payload.get("ema"), dict):
        for k, v in payload["ema"].items():
            if isinstance(v, torch.Tensor) and _is_flow_lm_weight_key(k):
                flow_state[k] = v.detach().cpu().contiguous()

    base_tensors = safetensors.torch.load_file(str(mimi_source_safetensors))
    merged: dict[str, torch.Tensor] = {
        k: v.detach().cpu().contiguous() for k, v in base_tensors.items() if k.startswith("mimi.")
    }
    merged.update(flow_state)

    tmp_out = out_safetensors_path.with_suffix(".tmp.safetensors")
    out_safetensors_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(merged, str(tmp_out))
    tmp_out.replace(out_safetensors_path)


def build_curriculum_configs(
    base_train_cfg: dict[str, Any],
    run_root: Path,
    phase1_steps: int = 300,
    phase2_steps: int = 4000,
    phase3_steps: int = 800,
    enable_phase3: bool = False,
    phase2_muon_lr: float = 4e-3,
    phase2_lr: float = 2e-4,
    distill_cfg_coef: float = 1.5,
    valid_freq: int = 500,
) -> list[tuple[str, Path, dict[str, Any]]]:
    """Generate `(phase_name, phase_run_dir, phase_cfg_dict)` for Phases 1, 2, and optional 3."""
    run_root = run_root.resolve()
    p1_dir = run_root / "phase1_embed_warmup"
    p2_dir = run_root / "phase2_joint_finetune"
    p3_dir = run_root / "phase3_cfg_distill"

    phases: list[tuple[str, Path, dict[str, Any]]] = []

    # --- Phase 1: Embedding Warmup (near-frozen backbone, frozen flow head) ---
    if phase1_steps > 0:
        c1 = copy.deepcopy(base_train_cfg)
        c1["run_dir"] = str(p1_dir)
        c1["start_from_pretrained"] = True
        c1["reset_text_embedding"] = True
        c1["freeze_head"] = True
        c1["stats_ema_steps"] = 0
        c1["flow_batch_multiplier"] = 4
        c1["text_dropout"] = 0.05
        c1["voice_dropout"] = 0.05
        c1["max_steps"] = int(phase1_steps)
        p1_vf = min(int(valid_freq), max(50, int(phase1_steps) // 2))
        c1["valid_freq"] = p1_vf
        c1["ckpt_freq"] = p1_vf
        c1["sample_freq"] = int(phase1_steps)
        c1["sample_cfg_coef"] = 1.0
        c1["num_ckpt_keep"] = 2
        c1.setdefault("optim", {})
        c1["optim"]["type"] = "muon"
        c1["optim"]["lr"] = 5e-4
        c1["optim"]["muon_lr"] = 2e-5
        c1["optim"]["weight_decay"] = 0.02
        c1["optim"]["schedule"] = "cosine"
        c1["optim"]["lr_min_ratio"] = 0.2
        c1["optim"]["warmup_steps"] = min(80, max(10, int(phase1_steps) // 5))
        c1["optim"]["max_norm"] = 1.0
        phases.append(("phase1_embed_warmup", p1_dir, c1))

    # --- Phase 2: Gentle Joint Fine-Tune with Best-Valid Selection ---
    c2 = copy.deepcopy(base_train_cfg)
    c2["run_dir"] = str(p2_dir)
    c2["start_from_pretrained"] = True
    c2["reset_text_embedding"] = phase1_steps <= 0
    c2["freeze_head"] = False
    c2["stats_ema_steps"] = 0
    c2["flow_batch_multiplier"] = 4
    c2["eos_loss_weight"] = float(base_train_cfg.get("eos_loss_weight", 0.15))
    c2["text_dropout"] = 0.15
    c2["voice_dropout"] = 0.15
    c2["max_steps"] = int(phase2_steps)
    p2_vf = min(int(valid_freq), max(50, int(phase2_steps)))
    c2["valid_freq"] = p2_vf
    c2["ckpt_freq"] = p2_vf
    c2["sample_cfg_coef"] = 1.0
    c2["num_ckpt_keep"] = int(base_train_cfg.get("num_ckpt_keep", 2))
    c2.setdefault("optim", {})
    c2["optim"]["type"] = "muon"
    c2["optim"]["lr"] = float(phase2_lr)
    c2["optim"]["muon_lr"] = float(phase2_muon_lr)
    c2["optim"]["weight_decay"] = 0.1
    c2["optim"]["schedule"] = "cosine"
    c2["optim"]["lr_min_ratio"] = 0.1
    c2["optim"]["warmup_steps"] = min(150, max(20, int(phase2_steps) // 10))
    c2["optim"]["max_norm"] = 1.0
    if phase1_steps > 0:
        c2.setdefault("model_overrides", {})
        c2["model_overrides"]["weights_path"] = str(p1_dir / "best_or_last_model.safetensors")
    phases.append(("phase2_joint_finetune", p2_dir, c2))

    # --- Phase 3: Optional Self-CFG Distillation (bakes CFG=1.5 into 6L single-pass model) ---
    if enable_phase3 and phase3_steps > 0:
        c3 = copy.deepcopy(base_train_cfg)
        c3["run_dir"] = str(p3_dir)
        c3["start_from_pretrained"] = True
        c3["reset_text_embedding"] = False
        c3["freeze_head"] = False
        c3["distill_cfg_coef"] = float(distill_cfg_coef)
        c3["stats_ema_steps"] = 0
        c3["text_dropout"] = 0.0
        c3["voice_dropout"] = 0.0
        c3["max_steps"] = int(phase3_steps)
        p3_vf = min(int(valid_freq), max(50, int(phase3_steps) // 2))
        c3["valid_freq"] = p3_vf
        c3["ckpt_freq"] = p3_vf
        c3["sample_cfg_coef"] = 1.0
        c3["num_ckpt_keep"] = 2
        c3["ema_decay"] = 0.9995
        c3.setdefault("optim", {})
        c3["optim"]["type"] = "muon"
        c3["optim"]["lr"] = 2e-4
        c3["optim"]["muon_lr"] = 5e-4
        c3["optim"]["weight_decay"] = 0.05
        c3["optim"]["schedule"] = "cosine"
        c3["optim"]["lr_min_ratio"] = 0.1
        c3["optim"]["warmup_steps"] = min(80, max(15, int(phase3_steps) // 8))
        c3["optim"]["max_norm"] = 1.0
        c3.setdefault("model_overrides", {})
        c3["model_overrides"]["weights_path"] = str(p2_dir / "best_or_last_model.safetensors")
        phases.append(("phase3_cfg_distill", p3_dir, c3))

    return phases


def resolve_phase_best_weights(phase_dir: Path) -> Path:
    """Pick `best_valid_model.safetensors` if available, else `model.safetensors`, stripping training-only keys."""
    best_st = phase_dir / "best_valid_model.safetensors"
    last_st = phase_dir / "model.safetensors"
    src = best_st if best_st.is_file() else (last_st if last_st.is_file() else None)
    if src is None:
        raise FileNotFoundError(
            f"Neither best_valid_model.safetensors nor model.safetensors found in {phase_dir}"
        )
    target = phase_dir / "best_or_last_model.safetensors"
    tensors = safetensors.torch.load_file(str(src))
    cleaned = {
        k: v.detach().cpu().contiguous()
        for k, v in tensors.items()
        if not k.startswith(("flow.", "flow_lm.flow."))
    }
    if len(cleaned) != len(tensors):
        tmp_out = target.with_suffix(".tmp.safetensors")
        safetensors.torch.save_file(cleaned, str(tmp_out))
        tmp_out.replace(target)
    else:
        shutil.copy2(src, target)
    return target


def _latest_ckpt_step(phase_dir: Path) -> int:
    if not phase_dir.is_dir():
        return 0
    steps = []
    for p in phase_dir.glob("checkpoint_*.pt"):
        m = re.search(r"checkpoint_(\d+)\.pt$", p.name)
        if m:
            steps.append(int(m.group(1)))
    return max(steps) if steps else 0


def run_phase_with_best_valid_tracker(
    phase_name: str,
    phase_dir: Path,
    cfg_path: Path,
    max_steps: int,
    pocket_tts_dir: Path,
    world_size: int = 1,
) -> Path:
    """Run one `pocket-tts` training phase while snapshotting `best_valid_model.safetensors`."""
    done_marker = phase_dir / "phase_complete.json"
    if done_marker.is_file() and (phase_dir / "model.safetensors").is_file():
        logger.info("[%s] Already completed; skipping to next phase.", phase_name)
        return resolve_phase_best_weights(phase_dir)

    existing_step = _latest_ckpt_step(phase_dir)
    if existing_step >= max_steps and (phase_dir / "model.safetensors").is_file():
        done_marker.write_text(json.dumps({"step": existing_step}), encoding="utf-8")
        logger.info("[%s] Found checkpoint at max_steps=%d; marking complete.", phase_name, max_steps)
        return resolve_phase_best_weights(phase_dir)

    best_meta_path = phase_dir / "best_valid_metrics.json"
    best_loss = float("inf")
    if best_meta_path.is_file():
        try:
            best_loss = float(json.loads(best_meta_path.read_text(encoding="utf-8"))["valid_loss"])
        except Exception:
            best_loss = float("inf")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if world_size > 1:
        cmd = [
            "torchrun",
            "--standalone",
            f"--nproc_per_node={world_size}",
            "-m",
            "training.train",
            str(cfg_path),
        ]
    else:
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        cmd = [sys.executable, "-u", "-m", "training.train", str(cfg_path)]

    logger.info("[%s] Launching (%d steps): %s", phase_name, max_steps, " ".join(cmd))

    pending_valid: dict[int, dict[str, Any]] = {}
    last_saved_ckpt: tuple[int, Path] | None = None

    proc = subprocess.Popen(
        cmd,
        cwd=str(pocket_tts_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()

        m_val = RE_VALID_LINE.search(line)
        if m_val:
            step = int(m_val.group(1))
            try:
                metrics = ast.literal_eval(m_val.group(2))
                # Use unweighted `flow_diag` (or `distill_mse` in Phase 3) instead of `loss`,
                # because LSD's learned `w_s_t` logvar shifts `loss` scale across steps.
                if "flow_diag" in metrics:
                    v_metric = float(metrics["flow_diag"])
                elif "distill_mse" in metrics:
                    v_metric = float(metrics["distill_mse"])
                else:
                    v_metric = float(metrics.get("loss", "inf"))
                pending_valid[step] = {"step": step, "valid_loss": v_metric, "metrics": metrics}
            except Exception:
                pass
            continue

        m_ckpt = RE_SAVED_CKPT.search(line)
        if m_ckpt:
            ckpt_p = Path(m_ckpt.group(1).strip())
            if not ckpt_p.is_absolute():
                ckpt_p = (pocket_tts_dir / ckpt_p).resolve()
            last_saved_ckpt = (int(m_ckpt.group(2)), ckpt_p)
            continue

        m_exp = RE_EXPORTED_ST.search(line)
        if m_exp:
            st_p = Path(m_exp.group(1).strip())
            if not st_p.is_absolute():
                st_p = (pocket_tts_dir / st_p).resolve()
            # Match against the validation step that just ran
            cand_step = last_saved_ckpt[0] if last_saved_ckpt else (max(pending_valid) if pending_valid else None)
            if cand_step is not None and cand_step in pending_valid and st_p.is_file():
                info = pending_valid[cand_step]
                v_loss = float(info["valid_loss"])
                if v_loss < best_loss:
                    best_loss = v_loss
                    best_st = phase_dir / "best_valid_model.safetensors"
                    if last_saved_ckpt and last_saved_ckpt[0] == cand_step and last_saved_ckpt[1].is_file():
                        build_merged_pocket_safetensors(last_saved_ckpt[1], st_p, best_st, use_ema=True)
                    else:
                        shutil.copy2(st_p, best_st)
                    best_meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
                    logger.info(
                        "[%s] New best valid_loss=%.4f at step %d -> saved %s",
                        phase_name,
                        best_loss,
                        cand_step,
                        best_st,
                    )

    ret = proc.wait()
    if ret != 0:
        raise SystemExit(f"Phase {phase_name} exited with non-zero code {ret}")

    best_out = resolve_phase_best_weights(phase_dir)
    done_marker.write_text(
        json.dumps({"max_steps": max_steps, "best_valid_loss": best_loss, "selected": str(best_out)}),
        encoding="utf-8",
    )
    return best_out


def run_curriculum(
    base_config_path: Path,
    pocket_tts_dir: Path,
    run_root: Path | None = None,
    world_size: int = 1,
    phase1_steps: int = 300,
    phase2_steps: int = 4000,
    phase3_steps: int = 800,
    enable_phase3: bool = False,
    phase2_muon_lr: float = 4e-3,
    phase2_lr: float = 2e-4,
    distill_cfg_coef: float = 1.5,
    valid_freq: int = 500,
) -> Path:
    """Execute the full multi-phase curriculum and copy the winning weights to `run_root/final_best_model.safetensors`."""
    base_cfg = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    target_root = (run_root or Path(base_cfg["run_dir"])).resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    cfg_out_dir = target_root / "curriculum_configs"
    cfg_out_dir.mkdir(parents=True, exist_ok=True)

    phases = build_curriculum_configs(
        base_train_cfg=base_cfg,
        run_root=target_root,
        phase1_steps=phase1_steps,
        phase2_steps=phase2_steps,
        phase3_steps=phase3_steps,
        enable_phase3=enable_phase3,
        phase2_muon_lr=phase2_muon_lr,
        phase2_lr=phase2_lr,
        distill_cfg_coef=distill_cfg_coef,
        valid_freq=valid_freq,
    )

    last_best: Path | None = None
    for phase_name, phase_dir, phase_cfg in phases:
        phase_cfg_file = cfg_out_dir / f"{phase_name}.yaml"
        phase_cfg_file.write_text(
            yaml.safe_dump(phase_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        last_best = run_phase_with_best_valid_tracker(
            phase_name=phase_name,
            phase_dir=phase_dir,
            cfg_path=phase_cfg_file,
            max_steps=int(phase_cfg["max_steps"]),
            pocket_tts_dir=pocket_tts_dir,
            world_size=world_size,
        )

    assert last_best is not None
    final_best = target_root / "final_best_model.safetensors"
    shutil.copy2(last_best, final_best)
    # Also place at `target_root/model.safetensors` so single-path export scripts find it directly
    shutil.copy2(last_best, target_root / "model.safetensors")
    logger.info("Curriculum complete! Final best weights written to: %s", final_best)
    return final_best


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s %(levelname)s %(name)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_config", type=Path, help="Base pocket-tts training YAML config")
    parser.add_argument(
        "--pocket-tts-dir",
        type=Path,
        default=Path("."),
        help="Path to the `kyutai-labs/pocket-tts` repository root",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=None,
        help="Root directory for phase subdirectories (defaults to `run_dir` in base_config)",
    )
    parser.add_argument("--world-size", type=int, default=1, help="Number of GPUs for DDP")
    parser.add_argument("--phase1-steps", type=int, default=500, help="Phase 1 embedding warmup steps")
    parser.add_argument("--phase2-steps", type=int, default=2400, help="Phase 2 joint fine-tune steps")
    parser.add_argument("--phase3-steps", type=int, default=800, help="Phase 3 self-CFG distill steps")
    parser.add_argument(
        "--no-phase3-distill",
        action="store_true",
        help="Skip Phase 3 self-CFG guidance baking and export Phase 2 best_valid_model directly",
    )
    parser.add_argument("--phase2-muon-lr", type=float, default=5e-4)
    parser.add_argument("--phase2-lr", type=float, default=1e-4)
    parser.add_argument("--distill-cfg-coef", type=float, default=1.5)
    parser.add_argument("--valid-freq", type=int, default=200)
    args = parser.parse_args()

    run_curriculum(
        base_config_path=args.base_config,
        pocket_tts_dir=args.pocket_tts_dir,
        run_root=args.run_root,
        world_size=args.world_size,
        phase1_steps=args.phase1_steps,
        phase2_steps=args.phase2_steps,
        phase3_steps=args.phase3_steps,
        enable_phase3=not args.no_phase3_distill,
        phase2_muon_lr=args.phase2_muon_lr,
        phase2_lr=args.phase2_lr,
        distill_cfg_coef=args.distill_cfg_coef,
        valid_freq=args.valid_freq,
    )


if __name__ == "__main__":
    main()
