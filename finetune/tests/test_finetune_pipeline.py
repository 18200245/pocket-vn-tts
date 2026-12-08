"""End-to-end unit and integration tests for the Vietnamese `sea-g2p` -> `pocket-tts` -> `xn-ptts` pipeline."""

from __future__ import annotations

import ast
import json
import math
import struct
import wave
from pathlib import Path

import pytest
import safetensors.torch
import sentencepiece as spm
import torch
import yaml
from tokenizers import Tokenizer

from finetune.apply_sea_g2p import (
    AlignmentFilterConfig,
    SentenceContextIPAMapper,
    align_entry_words_with_ipa,
    compute_recommended_params,
    convert_aligned_manifest,
    validate_and_pad_alignment,
)
from finetune.export_to_xn_ptts import (
    export_checkpoint,
    infer_xn_ptts_config,
    remap_pocket_to_xn_ptts,
)
from finetune.infer_vi import split_vietnamese_clauses, text_to_vi_ipa
from finetune.prepare_dataset import extract_norm_units, prepare_dataset
from finetune.train_vi_curriculum import build_curriculum_configs, build_merged_pocket_safetensors
from finetune.train_vi_tokenizer import measure_tokens_per_word, train_vi_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "finetune" / "configs"


def _write_dummy_wav(path: Path, duration_sec: float, sr: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(duration_sec * sr))
    # Simple 220 Hz sine wave
    samples = [int(8000 * math.sin(2.0 * math.pi * 220.0 * i / sr)) for i in range(n_samples)]
    raw = struct.pack(f"<{n_samples}h", *samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(raw)


def _make_mock_pocket_tensors(
    n_bins: int = 320,
    d_model: int = 64,
    num_layers: int = 2,
    ldim: int = 32,
    inner_dim: int = 32,
    lut_rank: int | None = None,
    zero_encoder: bool = False,
) -> dict[str, torch.Tensor]:
    lut_dim = lut_rank or d_model
    tensors: dict[str, torch.Tensor] = {
        "flow_lm.bos_before_voice": torch.randn(1, 1, d_model),
        "flow_lm.speaker_proj_weight": torch.randn(d_model, inner_dim),
        "flow_lm.conditioner.embed.weight": torch.randn(n_bins + 1, lut_dim),
        "flow_lm.emb_std": torch.ones(ldim),
        "flow_lm.emb_mean": torch.zeros(ldim),
        "flow_lm.bos_emb": torch.randn(ldim),
        "flow_lm.input_linear.weight": torch.randn(d_model, ldim),
        "flow_lm.out_norm.weight": torch.ones(d_model),
        "flow_lm.out_norm.bias": torch.zeros(d_model),
        "flow_lm.out_eos.weight": torch.randn(1, d_model),
        "flow_lm.out_eos.bias": torch.zeros(1),
        "flow_lm.flow_net.input_proj.weight": torch.randn(128, ldim),
        "flow_lm.flow_net.input_proj.bias": torch.zeros(128),
        "flow_lm.flow_net.cond_embed.weight": torch.randn(128, d_model),
        "flow_lm.flow_net.cond_embed.bias": torch.zeros(128),
        "flow_lm.flow_net.time_embed.0.freqs": torch.randn(64),
        "flow_lm.flow_net.time_embed.1.freqs": torch.randn(64),
        "flow_lm.flow_net.res_blocks.0.in_ln.weight": torch.ones(128),
        "flow_lm.flow.w_s_t": torch.randn(4, 4),  # training-only key; must be stripped
        "mimi.quantizer.output_proj.weight": torch.randn(512, ldim, 1),
        "mimi.quantizer.vq.layers.0.codebook": torch.randn(8, 32),  # unused; must be stripped
        "mimi.downsample.conv.conv.weight": torch.randn(inner_dim, 512, 4),
        "mimi.encoder.model.0.conv.weight": (
            torch.zeros(64, 1, 7) if zero_encoder else torch.randn(64, 1, 7)
        ),
        "mimi.decoder_transformer.transformer.layers.0.linear1.weight": torch.randn(2048, 512),
        "mimi.decoder_transformer.transformer.layers.1.linear1.weight": torch.randn(2048, 512),
    }
    if lut_rank is not None:
        tensors["flow_lm.conditioner.proj.weight"] = torch.randn(d_model, lut_rank)

    for layer in range(num_layers):
        p = f"flow_lm.transformer.layers.{layer}"
        tensors[f"{p}.self_attn.in_proj.weight"] = torch.randn(3 * d_model, d_model)
        tensors[f"{p}.self_attn.out_proj.weight"] = torch.randn(d_model, d_model)
        tensors[f"{p}.linear1.weight"] = torch.randn(4 * d_model, d_model)
        tensors[f"{p}.linear2.weight"] = torch.randn(d_model, 4 * d_model)
        tensors[f"{p}.norm1.weight"] = torch.ones(d_model)
        tensors[f"{p}.norm1.bias"] = torch.zeros(d_model)
        tensors[f"{p}.norm2.weight"] = torch.ones(d_model)
        tensors[f"{p}.norm2.bias"] = torch.zeros(d_model)
    return tensors


def test_sentence_context_ipa_preserves_codeswitching_and_oov_spans():
    mapper = SentenceContextIPAMapper()
    cases = [
        "Xin chào Việt Nam! Hôm nay ngày 04/12/2026, tôi fine-tune mô hình TTS đa giọng đọc.",
        "Bạn Nam gửi 500k vào tài khoản VietinBank lúc 9h30 sáng.",
        "Anh cho em hỏi AI này có chạy trên GPU A100 không?",
        "Đặt lịch họp với team dev nhé.",
        "I can do it.",
        "Let's go ăn phở bò tại VPBank; ngon lắm...",
        "Mua 1 a còng và core i 9 ở Vinhomes.",
        "... Xin chào?!",
    ]
    for raw in cases:
        norm_text = mapper.normalizer.normalize(raw, punc_norm=True)
        expected_full = mapper.g2p.convert(norm_text).lstrip(". ,!?;:").strip()
        full_ipa, per_word_ipas = mapper.map_sentence(norm_text)
        units = extract_norm_units(norm_text)

        assert len(per_word_ipas) == len(units), f"Word count mismatch on {raw!r}"
        assert " ".join(per_word_ipas) == full_ipa
        assert full_ipa == expected_full

    # Verify context disambiguation specifically:
    # 1. Pure English sentence must read "can" as English /kˈæn/, not Vietnamese "can"
    _, en_words = mapper.map_sentence("i can do it.")
    assert en_words[1] == "kˈæn"

    # 2. OOV compound "vietin" emits two space-separated chunks (`vˈi ˈɛtɪn`) inside ONE word slot
    norm_vb = mapper.normalizer.normalize("tài khoản VietinBank sáng nay.", punc_norm=True)
    _, vb_words = mapper.map_sentence(norm_vb)
    units_vb = [u.word for u in extract_norm_units(norm_vb)]
    vietin_idx = units_vb.index("vietin")
    assert " " in vb_words[vietin_idx], f"Expected multi-chunk OOV IPA, got {vb_words[vietin_idx]!r}"


def test_align_entry_words_recovers_when_ctc_drops_a_token():
    mapper = SentenceContextIPAMapper()
    entry = {
        "path": "/tmp/a.wav",
        "duration": 4.2,
        "norm_text": "xin chào <en>t t s</en> việt nam.",
        # Suppose CTC aligner dropped the middle 't' token
        "words": [
            {"word": "xin", "start": 0.1, "end": 0.4},
            {"word": "chào", "start": 0.45, "end": 0.8},
            {"word": "t", "start": 0.85, "end": 1.0},
            {"word": "s", "start": 1.2, "end": 1.4},
            {"word": "việt", "start": 1.5, "end": 1.9},
            {"word": "nam", "start": 1.95, "end": 2.4},
        ],
    }
    aligned = align_entry_words_with_ipa(entry, mapper)
    assert aligned is not None
    assert len(aligned["words"]) == 6
    # Every spoken phoneme from the full sentence is still preserved in `transcript`
    full_expected = mapper.g2p.convert(entry["norm_text"])
    assert aligned["transcript"] == full_expected

    # Even when CTC drops >5 consecutive short tokens, monotonic scan still recovers cleanly
    long_drop_entry = {
        "path": "/tmp/b.wav",
        "duration": 5.0,
        "norm_text": "xin <en>a b c d e f g</en> việt nam.",
        "words": [
            {"word": "xin", "start": 0.1, "end": 0.5},
            {"word": "việt", "start": 2.0, "end": 2.4},
            {"word": "nam", "start": 2.5, "end": 3.0},
        ],
    }
    recovered = align_entry_words_with_ipa(long_drop_entry, mapper)
    assert recovered is not None
    assert recovered["transcript"] == mapper.g2p.convert(long_drop_entry["norm_text"])


def test_prepare_dataset_and_apply_g2p_and_tokenizer_roundtrip(tmp_path: Path):
    raw_dir = tmp_path / "raw_dataset"
    sentences = [
        ("spk_north", 5.8, "Xin chào Việt Nam! Hôm nay trời đẹp quá."),
        ("spk_north", 3.4, "Bạn Nam gửi 500k vào tài khoản VietinBank lúc 9h30 sáng."),
        ("spk_north", 1.2, "Quá ngắn."),  # Must be filtered out (< 2.2s)
        ("spk_south", 6.4, "Anh cho em hỏi AI này có chạy trên GPU A100 không?"),
        ("spk_south", 4.1, "Đặt lịch họp với team dev vào ngày 04/12/2026 nhé."),
        ("spk_south", 4.0, "..."),  # Punctuation only -> filtered out
    ]
    for idx, (spk, dur, text) in enumerate(sentences):
        wav_path = raw_dir / spk / f"clip_{idx:03d}.wav"
        _write_dummy_wav(wav_path, dur, sr=16000)  # 16kHz input to exercise --resample-24k
        wav_path.with_suffix(".txt").write_text(text, encoding="utf-8")

    out_dir = tmp_path / "prepared"
    stats = prepare_dataset(
        input_path=raw_dir,
        output_dir=out_dir,
        min_duration=2.2,
        max_duration=30.0,
        valid_ratio=0.25,
        min_valid=1,
        resample_24k=True,
        seed=7,
    )
    assert stats["kept_records"] == 4
    assert stats["num_speakers"] == 2
    assert stats["skipped"]["too_short"] == 1
    assert stats["skipped"]["too_few_words"] == 1

    refs = json.loads((out_dir / "reference_voices.json").read_text(encoding="utf-8"))
    assert set(refs["speakers"].keys()) == {"spk_north", "spk_south"}

    # Simulate CTC forced alignment output (`train_ortho_aligned.jsonl`)
    mapper = SentenceContextIPAMapper()
    for split_name in ("train", "valid"):
        ortho_in = out_dir / f"{split_name}_ortho.jsonl"
        aligned_ortho = out_dir / f"{split_name}_ortho_aligned.jsonl"
        with open(ortho_in, encoding="utf-8") as fin, open(
            aligned_ortho, "w", encoding="utf-8"
        ) as fout:
            for line in fin:
                row = json.loads(line)
                orth_words = row["transcript"].split()
                step = (row["duration"] - 0.4) / max(1, len(orth_words))
                row["words"] = [
                    {
                        "word": w,
                        "start": round(0.2 + i * step, 3),
                        "end": round(0.2 + (i + 0.9) * step, 3),
                    }
                    for i, w in enumerate(orth_words)
                ]
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    train_ipa_texts = convert_aligned_manifest(
        out_dir / "train_ortho_aligned.jsonl", out_dir / "train_aligned.jsonl", mapper
    )
    valid_ipa_texts = convert_aligned_manifest(
        out_dir / "valid_ortho_aligned.jsonl", out_dir / "valid_aligned.jsonl", mapper
    )
    assert len(train_ipa_texts) + len(valid_ipa_texts) == 4

    # Train SentencePiece + HF tokenizer.json with automatic small-corpus vocab backoff
    corpus_path = out_dir / "phoneme_corpus.txt"
    # Repeat lines enough for SentencePiece Unigram trainer on a tiny fixture
    corpus_path.write_text("\n".join((train_ipa_texts + valid_ipa_texts) * 50) + "\n", encoding="utf-8")

    sp_path, json_path, actual_vocab = train_vi_tokenizer(
        inputs=[corpus_path],
        output_prefix=out_dir / "tokenizer",
        vocab_size=4000,
        json_out=out_dir / "tokenizer.json",
        auto_vocab_backoff=True,
    )
    assert sp_path.is_file() and json_path.is_file()
    assert 264 <= actual_vocab <= 4000

    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    hf = Tokenizer.from_file(str(json_path))
    for sample in train_ipa_texts + valid_ipa_texts:
        assert sp.encode(sample, out_type=int) == hf.encode(sample).ids


def test_export_to_xn_ptts_remaps_and_validates_tensors(tmp_path: Path):
    # First create a valid 320-bin tokenizer
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "sˈin tʃˈaː2w vˈiɛ6t̪ nˈaːm! ɗˈa6t̪ lˈi6c hˈɔ6p vˌəːɜj tˈiːm dˈɛv ɲˈɛɜ.\n" * 60,
        encoding="utf-8",
    )
    _, tok_json, vocab_size = train_vi_tokenizer(
        inputs=[corpus],
        output_prefix=tmp_path / "tok",
        vocab_size=320,
        json_out=tmp_path / "tokenizer.json",
    )

    # 1. Test safetensors export + low-rank proj remap + bos_before_voice remap
    mock_tensors = _make_mock_pocket_tensors(n_bins=vocab_size, lut_rank=32)
    src_st = tmp_path / "raw_pocket.safetensors"
    safetensors.torch.save_file(mock_tensors, str(src_st))

    export_dir = tmp_path / "exported_model"
    export_checkpoint(
        weights_path=src_st,
        tokenizer_json_path=tok_json,
        output_dir=export_dir,
    )

    cfg = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["languages"] == ["vi"]
    assert cfg["capitalize_first_letter"] is False
    assert cfg["eos_threshold"] == -1.5
    assert cfg["max_fit_tokens"] == 50
    assert cfg["cfg_null_audio_empty"] is True
    assert cfg["cfg_null_text_empty"] is True
    assert cfg["mimi"]["inner_dim"] == 32
    assert cfg["flow_lm"]["n_bins"] == vocab_size
    assert cfg["flow_lm"]["lut_dim"] == 32
    assert cfg["prefix_sinks"] == {"speaker_wavs": {"dropped_token": False}}

    exported_tensors = safetensors.torch.load_file(str(export_dir / "model.safetensors"))
    assert "flow_lm.condition_provider.conditioners.speaker_wavs.sink" in exported_tensors
    assert "flow_lm.conditioner.output_proj.weight" in exported_tensors
    assert "flow_lm.bos_before_voice" not in exported_tensors
    assert "flow_lm.flow.w_s_t" not in exported_tensors
    assert "mimi.quantizer.vq.layers.0.codebook" not in exported_tensors

    # 2. Test `.pt` checkpoint export with EMA override
    ema_marker = torch.full((vocab_size + 1, 32), 7.25)
    pt_payload = {
        "step": 10000,
        "model": {k: v for k, v in mock_tensors.items() if k.startswith("flow_lm.")},
        "ema": {"flow_lm.conditioner.embed.weight": ema_marker},
    }
    pt_path = tmp_path / "checkpoint_00010000.pt"
    torch.save(pt_payload, pt_path)
    export_pt_dir = tmp_path / "exported_from_pt"
    export_checkpoint(
        weights_path=pt_path,
        mimi_weights_path=src_st,
        tokenizer_json_path=tok_json,
        output_dir=export_pt_dir,
    )
    pt_exported = safetensors.torch.load_file(str(export_pt_dir / "model.safetensors"))
    assert torch.allclose(pt_exported["flow_lm.conditioner.embed.weight"], ema_marker)

    # 3. Reject zeroed `mimi.encoder.*` weights (`pocket-tts-without-voice-cloning` trap)
    zero_enc = remap_pocket_to_xn_ptts(_make_mock_pocket_tensors(n_bins=vocab_size, zero_encoder=True))
    with pytest.raises(ValueError, match="without-voice-cloning"):
        infer_xn_ptts_config(zero_enc, vocab_size=vocab_size)

    # 4. Reject tokenizer vocab mismatch
    with pytest.raises(ValueError, match="vocab_size"):
        infer_xn_ptts_config(exported_tensors, vocab_size=vocab_size + 10)

    # 5. Bundle explicit `sea_g2p.bin` into exported directory for native `ptts --lang vi`
    dummy_dict = tmp_path / "custom_sea_g2p.bin"
    dummy_dict.write_bytes(b"SEAP\x02\x00\x00\x00" + b"\x00" * 40)
    export_dict_dir = tmp_path / "exported_with_dict"
    export_checkpoint(
        weights_path=src_st,
        tokenizer_json_path=tok_json,
        output_dir=export_dict_dir,
        sea_g2p_dict_path=dummy_dict,
    )
    assert (export_dict_dir / "sea_g2p.bin").read_bytes() == dummy_dict.read_bytes()


def test_recommended_params_satisfy_pocket_tts_manifest_checks():
    for train_n, valid_n in [(8, 2), (120, 20), (1500, 80), (45000, 900)]:
        rec = compute_recommended_params(train_n, valid_n)
        bs = rec["batch_size"]
        procs = rec["loader_procs"]
        buckets = rec["num_bucket_batches"]
        assert train_n // procs >= buckets * bs
        assert valid_n >= bs


def test_infer_vi_text_conversion_edge_cases():
    with pytest.raises(ValueError):
        text_to_vi_ipa("   ")
    with pytest.raises(ValueError):
        text_to_vi_ipa("...")

    ipa = text_to_vi_ipa("... Đặt lịch họp lúc 9h30 nhé!")
    assert ipa.startswith("ɗˈa6t̪")
    assert not ipa.startswith(".")


def test_yaml_configs_and_colab_notebook_are_valid():
    for name in ("vi_pocket_24l.yaml", "vi_pocket_6l.yaml"):
        cfg = yaml.safe_load((CONFIGS_DIR / name).read_text(encoding="utf-8"))
        assert cfg["capitalize_first_letter"] is False
        assert "without-voice-cloning" not in cfg["weights_path"]
        assert cfg["flow_lm"]["insert_bos_before_voice"] is True
        assert cfg["flow_lm"]["lookup_table"]["tokenizer"] == "tokenizers"

    t_cfg = yaml.safe_load((CONFIGS_DIR / "finetune_vi_a100_teacher.yaml").read_text(encoding="utf-8"))
    assert t_cfg["reset_text_embedding"] is True
    assert t_cfg["start_from_pretrained"] is True
    assert t_cfg["batch_size"] * t_cfg["grad_accum_steps"] >= 64

    s_cfg = yaml.safe_load((CONFIGS_DIR / "distill_vi_a100_student.yaml").read_text(encoding="utf-8"))
    assert s_cfg["distill_cfg_coef"] == 2.0
    assert s_cfg["text_dropout"] == 0.0
    assert s_cfg["voice_dropout"] == 0.0

    sp_cfg = yaml.safe_load((CONFIGS_DIR / "finetune_vi_4h_1speaker.yaml").read_text(encoding="utf-8"))
    assert sp_cfg["model_config"].endswith("vi_pocket_6l.yaml")
    assert sp_cfg["reset_text_embedding"] is True
    assert sp_cfg["start_from_pretrained"] is True
    assert sp_cfg["voice_dropout"] == 0.2
    assert sp_cfg["text_dropout"] == 0.2
    assert sp_cfg["stats_ema_steps"] == 0
    assert sp_cfg["flow_batch_multiplier"] == 4
    assert float(sp_cfg["optim"]["lr"]) == 2e-4
    assert float(sp_cfg["optim"]["muon_lr"]) == 0.004
    assert sp_cfg["model_overrides"]["flow_lm.lookup_table.n_bins"] == 1024
    assert sp_cfg["batch_size"] * sp_cfg["grad_accum_steps"] >= 64

    for nb_name, min_cells in (
        ("colab_a100_vietnamese_tts.ipynb", 8),
        ("colab_a100_giongnunhe_4h.ipynb", 8),
        ("kaggle_giongnunhe_4h.ipynb", 8),
        ("colab_infer_vi.ipynb", 6),
    ):
        nb_path = REPO_ROOT / "finetune" / nb_name
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= min_cells
        for cell in code_cells:
            # Strip shell/magic lines (including backslash continuations) and parse Python syntax
            lines = []
            skip_cont = False
            for raw_line in "".join(cell["source"]).splitlines():
                stripped = raw_line.lstrip()
                if skip_cont:
                    skip_cont = raw_line.rstrip().endswith("\\")
                    continue
                if stripped.startswith(("!", "%")):
                    skip_cont = raw_line.rstrip().endswith("\\")
                    continue
                lines.append(raw_line)
            ast.parse("\n".join(lines))


def test_prepare_dataset_resolves_wavs_metadata_against_wav_dir(tmp_path: Path):
    ds_root = tmp_path / "giongnunhe"
    wav_dir = ds_root / "wav"
    rows = [
        ("wavs/utt_00000.wav", 3.2, "ma môn, Sơ Thánh Tông"),
        (
            "wavs/utt_00001.wav",
            6.5,
            "Biển mây trùng trùng, sóng cả cuộn trào, từng toà sơn phong muôn hình vạn trạng tựa như những hòn đảo giữa biển mây, dày đặc như sao răng, tựa như quần cờ trên bàn cờ.",
        ),
        (
            "wavs/utt_00002.wav",
            5.1,
            "mà ở vòng ngoài cùng của bàn cờ, một tòa sơn phong rõ ràng thấp hơn một bậc so với những ngọn núi khác.",
        ),
    ]
    meta_lines = []
    for rel_path, dur, text in rows:
        _write_dummy_wav(wav_dir / Path(rel_path).name, dur, sr=24000)
        meta_lines.append(f"{rel_path}|{text}")
    meta_csv = ds_root / "metadata.csv"
    meta_csv.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_4h"
    stats = prepare_dataset(
        input_path=meta_csv,
        output_dir=out_dir,
        default_speaker="giongnunhe",
        min_duration=2.2,
        max_duration=30.0,
        valid_ratio=0.33,
        min_valid=1,
        resample_24k=False,
    )
    assert stats["kept_records"] == 3
    assert stats["num_speakers"] == 1
    assert stats["skipped"] == {}
    refs = json.loads((out_dir / "reference_voices.json").read_text(encoding="utf-8"))
    assert refs["default_speaker"] == "giongnunhe"
    assert set(refs["speakers"].keys()) == {"giongnunhe"}


def test_prepare_dataset_supports_kaggle_three_column_pipe_metadata(tmp_path: Path):
    ds_root = tmp_path / "kaggle_giongnunhe"
    wavs_dir = ds_root / "wavs"
    rows = [
        ("utt_00000.wav", 3.4, "ma môn, Sơ Thánh Tông"),
        (
            "utt_00001.wav",
            6.2,
            "Biển mây trùng trùng, sóng cả cuộn trào, từng tòa sơn phong muôn hình vạn trạng.",
        ),
        (
            "utt_00002.wav",
            4.8,
            "Mà ở vòng ngoài cùng của bàn cờ, một tòa sơn phong rõ ràng thấp hơn một bậc.",
        ),
    ]
    meta_lines = []
    for fname, dur, text in rows:
        _write_dummy_wav(wavs_dir / fname, dur, sr=24000)
        meta_lines.append(f"{fname}|giongnunhe|{text}")
    meta_csv = ds_root / "metadata.csv"
    meta_csv.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_kaggle"
    stats = prepare_dataset(
        input_path=meta_csv,
        audio_root=ds_root,
        output_dir=out_dir,
        min_duration=2.2,
        max_duration=30.0,
        valid_ratio=0.33,
        min_valid=1,
        resample_24k=False,
    )
    assert stats["kept_records"] == 3
    assert stats["num_speakers"] == 1
    assert stats["skipped"] == {}
    refs = json.loads((out_dir / "reference_voices.json").read_text(encoding="utf-8"))
    assert refs["default_speaker"] == "giongnunhe"
    assert set(refs["speakers"].keys()) == {"giongnunhe"}


def test_syllable_aware_ipa_tokenizer_avoids_microtoken_shattering(tmp_path: Path):
    sample_texts = [
        "Biển mây trùng trùng, sóng cả cuộn trào, từng tòa sơn phong muôn hình vạn trạng tựa như những hòn đảo giữa biển mây, dày đặc như sao giăng, tựa như quân cờ trên bàn cờ.",
        "Hắn đứng chắp tay sau lưng trên đỉnh núi cao, ánh mắt lặng lẽ nhìn xuống vạn dặm sơn hà phía dưới, trong lòng dâng lên một nỗi niềm khó tả.",
        "Xin chào Việt Nam! Hôm nay trời đẹp quá, chúng ta cùng đi dạo quanh hồ Hoàn Kiếm nhé.",
        "Mỗi buổi sáng thức dậy, nàng đều mở cửa sổ đón làn gió mát lành từ thung lũng thổi lên; nghe tiếng chim hót líu lo: thật bình yên.",
    ]
    ipas = [text_to_vi_ipa(s) for s in sample_texts]
    corpus = tmp_path / "syll_corpus.txt"
    corpus.write_text("\n".join(ipas * 100) + "\n", encoding="utf-8")

    sp_path, json_path, actual_vocab = train_vi_tokenizer(
        inputs=[corpus],
        output_prefix=tmp_path / "tok_syll",
        vocab_size=400,
        json_out=tmp_path / "tok_syll.json",
    )
    assert actual_vocab == 400
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    hf = Tokenizer.from_file(str(json_path))

    for ipa in ipas:
        assert sp.encode(ipa, out_type=int) == hf.encode(ipa).ids

    avg_tpw = measure_tokens_per_word(hf, ipas)
    # Previously ~5.2 tokens/word due to Latin/Common/Number splitting; now <= 2.9 even on a 134-piece toy vocab
    assert avg_tpw <= 2.9, f"Expected syllable-grouped density <= 2.9 tok/word, got {avg_tpw:.2f}"
    pieces = hf.encode(ipas[0]).tokens
    assert "▁tʃˈu2ŋ" in pieces or "▁tʃˈaː2w" in pieces


def test_ctc_alignment_filter_and_tail_padding(tmp_path: Path):
    mapper = SentenceContextIPAMapper()
    good_entry = {
        "path": "/tmp/good.wav",
        "duration": 2.50,
        "norm_text": "xin chào việt nam.",
        "words": [
            {"word": "xin", "start": 0.20, "end": 0.55},
            {"word": "chào", "start": 0.60, "end": 1.05},
            {"word": "việt", "start": 1.10, "end": 1.60},
            {"word": "nam", "start": 1.65, "end": 2.42},
        ],
    }
    checked, reason = validate_and_pad_alignment(good_entry, AlignmentFilterConfig(tail_pad_sec=0.12))
    assert reason == "ok" and checked is not None
    # Clamped cleanly to duration (2.42 + 0.12 = 2.54 -> clamped to 2.50) without touching mid words
    assert checked["words"][-1]["end"] == 2.50
    assert checked["words"][0]["end"] == 0.55

    # Missing boundary timestamp -> rejected
    bad_boundary = dict(good_entry)
    bad_boundary["words"] = [
        {"word": "xin", "start": None, "end": None},
        {"word": "chào", "start": 0.6, "end": 1.0},
    ]
    assert validate_and_pad_alignment(bad_boundary)[1] == "missing_boundary_timestamp"

    # Excessive trailing unaligned audio (> 2.5s) -> rejected
    bad_tail = dict(good_entry, duration=6.50)
    assert validate_and_pad_alignment(bad_tail)[1] == "excessive_trailing_gap"

    # Manifest conversion also invalidates stale precomputed `*_latents.jsonl` & `.meta.json`
    in_jsonl = tmp_path / "train_ortho_aligned.jsonl"
    out_jsonl = tmp_path / "train_aligned.jsonl"
    stale_latents = tmp_path / "train_aligned_latents.jsonl"
    stale_meta = tmp_path / "train_aligned_latents.meta.json"
    stale_latents.write_text('{"latents_file": "old"}\n', encoding="utf-8")
    stale_meta.write_text('{"mimi_hash": "abc"}\n', encoding="utf-8")

    in_jsonl.write_text(
        json.dumps(good_entry, ensure_ascii=False)
        + "\n"
        + json.dumps(bad_tail, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    kept = convert_aligned_manifest(in_jsonl, out_jsonl, mapper)
    assert len(kept) == 1
    assert not stale_latents.exists()
    assert not stale_meta.exists()


def test_split_vietnamese_clauses_and_curriculum_builder(tmp_path: Path):
    prose = (
        "Biển mây trùng trùng, sóng cả cuộn trào, từng tòa sơn phong muôn hình vạn trạng "
        "tựa như những hòn đảo giữa biển mây, dày đặc như sao giăng, tựa như quân cờ trên bàn cờ."
    )
    clauses = split_vietnamese_clauses(prose, max_words=12)
    assert len(clauses) >= 3
    for seg, is_end in clauses[:-1]:
        assert not is_end
        assert seg.endswith(",")
        assert len(seg.split()) <= 12
    assert clauses[-1][1] is True
    assert clauses[-1][0].endswith(".")

    base_cfg = yaml.safe_load((CONFIGS_DIR / "finetune_vi_4h_1speaker.yaml").read_text(encoding="utf-8"))
    phases = build_curriculum_configs(
        base_train_cfg=base_cfg,
        run_root=tmp_path / "runs",
        phase1_steps=500,
        phase2_steps=2400,
        phase3_steps=800,
        enable_phase3=True,
    )
    assert [p[0] for p in phases] == [
        "phase1_embed_warmup",
        "phase2_joint_finetune",
        "phase3_cfg_distill",
    ]
    p1, p2, p3 = phases[0][2], phases[1][2], phases[2][2]
    assert p1["freeze_head"] is True and p1["reset_text_embedding"] is True
    assert p1["optim"]["muon_lr"] == 2e-5 and p1["stats_ema_steps"] == 0
    assert p2["reset_text_embedding"] is False and p2["optim"]["muon_lr"] == 4e-3
    assert p2["voice_dropout"] == 0.15 and p2["text_dropout"] == 0.15
    assert p2["model_overrides"]["weights_path"].endswith("best_or_last_model.safetensors")
    assert p3["distill_cfg_coef"] == 1.5
    assert p3["voice_dropout"] == 0.0 and p3["text_dropout"] == 0.0

    # Verify build_merged_pocket_safetensors prefers EMA weights and preserves mimi.*
    mock_st = _make_mock_pocket_tensors(n_bins=128)
    mimi_src = tmp_path / "base_model.safetensors"
    safetensors.torch.save_file(mock_st, str(mimi_src))

    ema_bos = torch.full_like(mock_st["flow_lm.bos_emb"], 3.1415)
    ckpt_pt = tmp_path / "checkpoint_00001000.pt"
    ckpt_model = {k: v for k, v in mock_st.items() if k.startswith("flow_lm.")}
    # Simulate TrainableTTS training-only LSD weighting net keys inside checkpoint.pt
    ckpt_model["flow.w_s_t.0.weight"] = torch.randn(4, 4)
    ckpt_model["flow.w_s_t.0.bias"] = torch.randn(4)
    torch.save(
        {
            "model": ckpt_model,
            "ema": {"flow_lm.bos_emb": ema_bos, "flow.w_s_t.0.weight": torch.randn(4, 4)},
        },
        ckpt_pt,
    )
    merged_out = tmp_path / "best_valid_model.safetensors"
    build_merged_pocket_safetensors(ckpt_pt, mimi_src, merged_out, use_ema=True)
    loaded = safetensors.torch.load_file(str(merged_out))
    assert "mimi.encoder.model.0.conv.weight" in loaded
    assert torch.allclose(loaded["flow_lm.bos_emb"], ema_bos)
    assert not any(k.startswith(("flow.", "flow_lm.flow.")) for k in loaded)
