#!/usr/bin/env bash
# End-to-end multi-speaker Vietnamese TTS fine-tuning & export on Google Colab A100 (80GB VRAM).
#
# Environment variables (all overridable):
#   DATASET_INPUT    Path to raw dataset directory or manifest (.jsonl / .csv / .tsv)
#   WORK_DIR         Persistent working directory (e.g. /content/drive/MyDrive/vi_ptts_work)
#   XN_PTTS_DIR      Path to this `xn-ptts` repository checkout
#   POCKET_TTS_DIR   Where `kyutai-labs/pocket-tts` is cloned (default: /content/pocket-tts)
#   CTC_MODEL        Vietnamese CTC model for word-level forced alignment
#   VOCAB_SIZE       SentencePiece / LUT vocabulary size (default: 4000)
#
# Usage:
#   DATASET_INPUT=/content/dataset WORK_DIR=/content/drive/MyDrive/vi_ptts bash finetune/run_colab_a100.sh all
#   bash finetune/run_colab_a100.sh <setup|prep|align|g2p|tok|teacher|cache|student|export>

set -euo pipefail

STAGE="${1:-all}"
XN_PTTS_DIR="${XN_PTTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
POCKET_TTS_DIR="${POCKET_TTS_DIR:-/content/pocket-tts}"
WORK_DIR="${WORK_DIR:-/content/vi_ptts_work}"
DATASET_INPUT="${DATASET_INPUT:-}"
CTC_MODEL="${CTC_MODEL:-nguyenvulebinh/wav2vec2-base-vietnamese-250h}"
VOCAB_SIZE="${VOCAB_SIZE:-4000}"

DATA_DIR="${WORK_DIR}/data"
RUNS_DIR="${WORK_DIR}/runs"
EXPORT_DIR="${WORK_DIR}/my_vi_model"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONPATH="${XN_PTTS_DIR}:${POCKET_TTS_DIR}:${PYTHONPATH:-}"

run_setup() {
  echo "[1/8] Setting up pocket-tts + sea-g2p environment on A100..."
  nvidia-smi || true
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  if [ ! -d "${POCKET_TTS_DIR}" ]; then
    git clone --depth 1 https://github.com/kyutai-labs/pocket-tts.git "${POCKET_TTS_DIR}"
  fi
  pip install -q -U "sea-g2p>=0.10.0" soundfile scipy pyyaml safetensors tokenizers sentencepiece typer tqdm pydantic sphn transformers accelerate huggingface_hub einops jiwer whisper-normalizer
  pip install -q --no-deps -e "${POCKET_TTS_DIR}"
  mkdir -p "${DATA_DIR}" "${RUNS_DIR}" "${EXPORT_DIR}"
}

run_prep() {
  if [ -z "${DATASET_INPUT}" ]; then
    echo "Error: set DATASET_INPUT=/path/to/your/11gb_vi_dataset" >&2
    exit 1
  fi
  echo "[2/8] Auditing, normalizing (sea-g2p), and splitting multi-speaker dataset..."
  python "${XN_PTTS_DIR}/finetune/prepare_dataset.py" \
    --input "${DATASET_INPUT}" \
    --output-dir "${DATA_DIR}" \
    --min-duration 2.2 \
    --max-duration 30.0 \
    --valid-ratio 0.02 \
    --min-valid 64 \
    --resample-24k
}

run_align() {
  echo "[3/8] Running GPU batched CTC forced alignment (${CTC_MODEL})..."
  (
    cd "${POCKET_TTS_DIR}"
    python -m training.scripts.align_data \
      "${DATA_DIR}/train_ortho.jsonl" \
      "${DATA_DIR}/train_ortho_aligned.jsonl" \
      --model "${CTC_MODEL}" \
      --device cuda \
      --batch-size 64 \
      --resume
    python -m training.scripts.align_data \
      "${DATA_DIR}/valid_ortho.jsonl" \
      "${DATA_DIR}/valid_ortho_aligned.jsonl" \
      --model "${CTC_MODEL}" \
      --device cuda \
      --batch-size 64 \
      --resume
  )
}

run_g2p() {
  echo "[4/8] Mapping full-sentence sea-g2p Vietnamese IPA onto aligned word spans..."
  python "${XN_PTTS_DIR}/finetune/apply_sea_g2p.py" \
    --train-in "${DATA_DIR}/train_ortho_aligned.jsonl" \
    --valid-in "${DATA_DIR}/valid_ortho_aligned.jsonl" \
    --train-out "${DATA_DIR}/train_aligned.jsonl" \
    --valid-out "${DATA_DIR}/valid_aligned.jsonl" \
    --corpus-out "${DATA_DIR}/phoneme_corpus.txt" \
    --params-out "${DATA_DIR}/recommended_training_params.json"
}

run_tok() {
  echo "[5/8] Training SentencePiece Unigram + HuggingFace tokenizer.json..."
  python "${XN_PTTS_DIR}/finetune/train_vi_tokenizer.py" \
    "${DATA_DIR}/phoneme_corpus.txt" \
    --output-prefix "${DATA_DIR}/tokenizer" \
    --json-out "${DATA_DIR}/tokenizer.json" \
    --vocab-size "${VOCAB_SIZE}"
}

prepare_runtime_configs() {
  ACTUAL_VOCAB="$(python -c "from tokenizers import Tokenizer; print(Tokenizer.from_file('${DATA_DIR}/tokenizer.json').get_vocab_size())")"
  mkdir -p "${WORK_DIR}/configs"
  cp "${XN_PTTS_DIR}/finetune/configs/vi_pocket_24l.yaml" "${WORK_DIR}/configs/vi_pocket_24l.yaml"
  cp "${XN_PTTS_DIR}/finetune/configs/vi_pocket_6l.yaml" "${WORK_DIR}/configs/vi_pocket_6l.yaml"

  python - "${XN_PTTS_DIR}" "${WORK_DIR}" "${DATA_DIR}" "${RUNS_DIR}" "${ACTUAL_VOCAB}" <<'PY'
import json, sys, yaml
from pathlib import Path

xn_dir, work_dir, data_dir, runs_dir, vocab = (
    Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
)
rec_path = data_dir / "recommended_training_params.json"
rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}

for arch_name in ("vi_pocket_24l.yaml", "vi_pocket_6l.yaml"):
    arch_p = work_dir / "configs" / arch_name
    arch = yaml.safe_load(arch_p.read_text())
    arch["flow_lm"]["lookup_table"]["n_bins"] = vocab
    arch["flow_lm"]["lookup_table"]["tokenizer_path"] = str(data_dir / "tokenizer.json")
    arch_p.write_text(yaml.safe_dump(arch, sort_keys=False))

t_cfg = yaml.safe_load((xn_dir / "finetune/configs/finetune_vi_a100_teacher.yaml").read_text())
t_cfg["model_config"] = str(work_dir / "configs/vi_pocket_24l.yaml")
t_cfg["model_overrides"] = {
    "flow_lm.lookup_table.n_bins": vocab,
    "flow_lm.lookup_table.tokenizer_path": str(data_dir / "tokenizer.json"),
}
t_cfg["data"]["train_jsonl"] = str(data_dir / "train_aligned.jsonl")
t_cfg["data"]["valid_jsonl"] = str(data_dir / "valid_aligned.jsonl")
t_cfg["run_dir"] = str(runs_dir / "vi_teacher_24l")
if rec:
    t_cfg["batch_size"] = rec["batch_size"]
    t_cfg["grad_accum_steps"] = rec["grad_accum_steps"]
    t_cfg["data"]["loader_procs"] = rec["loader_procs"]
    t_cfg["data"]["num_bucket_batches"] = rec["num_bucket_batches"]
    t_cfg["num_valid_batches"] = rec["num_valid_batches"]
(work_dir / "configs/finetune_vi_a100_teacher.yaml").write_text(
    yaml.safe_dump(t_cfg, sort_keys=False, allow_unicode=True)
)

s_cfg = yaml.safe_load((xn_dir / "finetune/configs/distill_vi_a100_student.yaml").read_text())
s_cfg["model_config"] = str(work_dir / "configs/vi_pocket_6l.yaml")
s_cfg["model_overrides"] = {
    "flow_lm.lookup_table.n_bins": vocab,
    "flow_lm.lookup_table.tokenizer_path": str(data_dir / "tokenizer.json"),
}
s_cfg["distill_teacher_config"] = str(work_dir / "configs/vi_pocket_24l.yaml")
s_cfg["distill_teacher_overrides"] = dict(s_cfg["model_overrides"])
ckpts = sorted((runs_dir / "vi_teacher_24l").glob("checkpoint_*.pt"))
s_cfg["distill_teacher_weights"] = str(
    ckpts[-1] if ckpts else (runs_dir / "vi_teacher_24l/model.safetensors")
)
s_cfg["data"]["train_jsonl"] = str(data_dir / "train_aligned.jsonl")
s_cfg["data"]["valid_jsonl"] = str(data_dir / "valid_aligned.jsonl")
s_cfg["run_dir"] = str(runs_dir / "vi_student_6l")
teacher_cache = data_dir / "teacher_cache"
if teacher_cache.is_dir() and any(teacher_cache.iterdir()):
    s_cfg["distill_teacher_cache"] = str(teacher_cache)
if rec:
    s_cfg["batch_size"] = rec["batch_size"]
    s_cfg["grad_accum_steps"] = rec["grad_accum_steps"]
    s_cfg["data"]["loader_procs"] = rec["loader_procs"]
    s_cfg["data"]["num_bucket_batches"] = rec["num_bucket_batches"]
    s_cfg["num_valid_batches"] = rec["num_valid_batches"]
(work_dir / "configs/distill_vi_a100_student.yaml").write_text(
    yaml.safe_dump(s_cfg, sort_keys=False, allow_unicode=True)
)
PY
}

run_teacher() {
  prepare_runtime_configs
  echo "[6/8] Fine-tuning 24-layer Teacher on A100 80GB..."
  (
    cd "${POCKET_TTS_DIR}"
    python -m training.train "${WORK_DIR}/configs/finetune_vi_a100_teacher.yaml"
  )
}

run_cache() {
  prepare_runtime_configs
  echo "[Optional] Building cached Teacher targets for 3x faster distillation..."
  (
    cd "${POCKET_TTS_DIR}"
    python -m training.scripts.build_teacher_cache \
      "${WORK_DIR}/configs/distill_vi_a100_student.yaml" \
      "${DATA_DIR}/teacher_cache" \
      --rows 500000
  )
}

run_student() {
  prepare_runtime_configs
  echo "[7/8] Distilling 24L Teacher -> 6L Student (CFG=2.0 baked in)..."
  (
    cd "${POCKET_TTS_DIR}"
    python -m training.train "${WORK_DIR}/configs/distill_vi_a100_student.yaml"
  )
}

run_export() {
  echo "[8/8] Exporting trained checkpoint + speaker voices to xn-ptts..."
  SRC_WEIGHTS="${RUNS_DIR}/vi_student_6l/model.safetensors"
  if [ ! -f "${SRC_WEIGHTS}" ]; then
    SRC_WEIGHTS="${RUNS_DIR}/vi_teacher_24l/model.safetensors"
  fi
  QUANT_ARGS=()
  if command -v cargo >/dev/null 2>&1; then
    QUANT_ARGS=(--quantize q8_0)
  fi
  (
    cd "${XN_PTTS_DIR}"
    python "${XN_PTTS_DIR}/finetune/export_to_xn_ptts.py" \
      --weights "${SRC_WEIGHTS}" \
      --tokenizer "${DATA_DIR}/tokenizer.json" \
      --reference-voices "${DATA_DIR}/reference_voices.json" \
      --output-dir "${EXPORT_DIR}" \
      "${QUANT_ARGS[@]}"
  )
  echo "Export complete at: ${EXPORT_DIR}"
}

case "${STAGE}" in
  setup)   run_setup ;;
  prep)    run_prep ;;
  align)   run_align ;;
  g2p)     run_g2p ;;
  tok)     run_tok ;;
  teacher) run_teacher ;;
  cache)   run_cache ;;
  student) run_student ;;
  export)  run_export ;;
  all)
    run_setup
    run_prep
    run_align
    run_g2p
    run_tok
    run_teacher
    run_student
    run_export
    ;;
  *)
    echo "Unknown stage: ${STAGE}" >&2
    exit 1
    ;;
esac
