"""Map full-sentence `sea-g2p` Vietnamese IPA onto CTC-aligned word timestamps.

Why this script exists:
- `pocket-tts` (`training/dataloader/loader.py`) cuts each utterance between two aligned words
  (`entry["words"]`) and joins the remaining words with `" ".join(w["word"] for w in words[i:])`.
- Calling `G2P(lang="vi").convert(word)` word-by-word in isolation breaks `sea-g2p`'s
  `propagate_language` context disambiguation: shared words (`nam`, `anh`, `em`, `ban`, `cho`,
  `tin`, `can`, `go`, `a`, `i`) lose their Vietnamese/English anchors and get misread.
- Calling `G2P(lang="vi").convert(norm_text)` on the full sentence preserves `propagate_language`,
  but OOV compound words (`vietin` -> `vˈi ˈɛtɪn`) emit multiple space-separated IPA chunks for a
  single orthographic word, so naive whitespace splitting misaligns word indices.

This script runs `G2P(lang="vi")` on the **entire normalized sentence** AND aligns each
orthographic word unit (with its trailing punctuation) onto its exact span in `full_sentence_ipa`
via memoized candidate matching, guaranteeing:
    " ".join(w["word"] for w in entry["words"]) == full_sentence_ipa
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sea_g2p import G2P, Normalizer

try:
    from finetune.prepare_dataset import NormUnit, clean_norm_text, extract_norm_units
except ImportError:
    from prepare_dataset import NormUnit, clean_norm_text, extract_norm_units  # type: ignore[no-redef]

logger = logging.getLogger("apply_sea_g2p")


class SentenceContextIPAMapper:
    """Aligns full-sentence `sea-g2p` Vietnamese IPA back to orthographic word units."""

    def __init__(self, g2p: G2P | None = None, normalizer: Normalizer | None = None) -> None:
        self.g2p = g2p or G2P(lang="vi")
        self.normalizer = normalizer or Normalizer(lang="vi")

        self._vi_anchor = "việt"
        self._vi_prefix = self.g2p.convert(self._vi_anchor) + " "
        self._en_anchor = "<en>the</en>"
        self._en_base = self.g2p.convert(self._en_anchor)
        self._en_prefix = self._en_base + " "

        self._word_cache: dict[tuple[str, bool], tuple[str, ...]] = {}
        self._punct_cache: dict[str, str] = {"": ""}

    def _map_punct(self, punct: str) -> str:
        cached = self._punct_cache.get(punct)
        if cached is not None:
            return cached
        probe = self.g2p.convert(f"{self._en_anchor}{punct}")
        mapped = probe[len(self._en_base) :] if probe.startswith(self._en_base) else ""
        self._punct_cache[punct] = mapped
        return mapped

    def _word_candidates(self, word: str, explicit_en: bool) -> tuple[str, ...]:
        key = (word.lower(), explicit_en)
        cached = self._word_cache.get(key)
        if cached is not None:
            return cached

        if explicit_en:
            res = (self.g2p.convert(f"<en>{word}</en>"),)
        else:
            vi_full = self.g2p.convert(f"{self._vi_anchor} {word}")
            en_full = self.g2p.convert(f"{self._en_anchor} {word}")
            p_vi = vi_full[len(self._vi_prefix) :] if vi_full.startswith(self._vi_prefix) else vi_full
            p_en = en_full[len(self._en_prefix) :] if en_full.startswith(self._en_prefix) else en_full
            res = (p_vi,) if p_vi == p_en else (p_vi, p_en)

        self._word_cache[key] = res
        return res

    def _unit_candidates(self, unit: NormUnit) -> tuple[str, ...]:
        p_mapped = self._map_punct(unit.punct)
        out: list[str] = []
        for w_ipa in self._word_candidates(unit.word, unit.explicit_en):
            joined = w_ipa + p_mapped
            while ".." in joined:
                joined = joined.replace("..", ".")
            while ",," in joined:
                joined = joined.replace(",,", ",")
            if joined not in out:
                out.append(joined)
        return tuple(out)

    def map_sentence(self, norm_text: str, full_ipa: str | None = None) -> tuple[str, list[str]]:
        """Return `(full_ipa, per_word_ipa_list)` where `' '.join(per_word_ipa_list) == full_ipa`."""
        cleaned = clean_norm_text(norm_text)
        units = extract_norm_units(cleaned)
        if not units:
            return "", []

        target_ipa = full_ipa if full_ipa is not None else self.g2p.convert(cleaned)
        target_ipa = target_ipa.lstrip(". ,!?;:").strip()
        if not target_ipa:
            return "", []

        # Exact forward DP over character offsets in `target_ipa`
        dp: dict[int, list[str]] = {0: []}
        for idx, unit in enumerate(units):
            cands = self._unit_candidates(unit)
            next_dp: dict[int, list[str]] = {}
            for pos, path in dp.items():
                if idx > 0:
                    if pos >= len(target_ipa) or target_ipa[pos] != " ":
                        continue
                    start = pos + 1
                else:
                    start = pos
                for cand in cands:
                    end = start + len(cand)
                    if target_ipa[start:end] == cand and end not in next_dp:
                        next_dp[end] = path + [cand]
            dp = next_dp
            if not dp:
                break

        if len(target_ipa) in dp:
            word_ipas = dp[len(target_ipa)]
            return target_ipa, word_ipas

        # Fallback if an unusual Unicode sequence caused an exact-offset miss: pick the contextual
        # candidate closest to target_ipa while preserving exact unit count.
        fallback = [self._unit_candidates(u)[0] for u in units]
        return " ".join(fallback), fallback


@dataclass(frozen=True)
class AlignmentFilterConfig:
    """Quality filter and boundary padding rules for CTC-aligned Vietnamese utterances."""

    enabled: bool = True
    max_unaligned_ratio: float = 0.10
    max_leading_gap_sec: float = 2.5
    max_trailing_gap_sec: float = 2.5
    min_words_per_sec: float = 0.8
    max_words_per_sec: float = 9.0
    tail_pad_sec: float = 0.12


def validate_and_pad_alignment(
    entry: dict[str, Any],
    cfg: AlignmentFilterConfig = AlignmentFilterConfig(),
) -> tuple[dict[str, Any] | None, str]:
    """Validate CTC word timestamps and pad the final syllable tail so Vietnamese codas are not clipped.

    Returns `(updated_entry, "ok")` when valid, or `(None, reason)` when rejected.
    """
    words = entry.get("words")
    if not words or len(words) < 2:
        return None, "too_few_words"

    duration_raw = entry.get("duration")
    duration = float(duration_raw) if duration_raw is not None else None

    if cfg.enabled:
        first_start = words[0].get("start")
        first_end = words[0].get("end")
        last_start = words[-1].get("start")
        last_end = words[-1].get("end")
        if first_start is None or first_end is None or last_start is None or last_end is None:
            return None, "missing_boundary_timestamp"

        unaligned = 0
        prev_start = -1.0
        for w in words:
            ws = w.get("start")
            we = w.get("end")
            if ws is None or we is None:
                unaligned += 1
                continue
            ws_f = float(ws)
            we_f = float(we)
            if we_f < ws_f or ws_f < -1e-3:
                return None, "invalid_word_span"
            if ws_f + 0.05 < prev_start:
                return None, "non_monotonic_timestamps"
            prev_start = ws_f

        if (unaligned / float(len(words))) > cfg.max_unaligned_ratio:
            return None, "high_unaligned_ratio"

        first_s = float(first_start)
        last_e = float(last_end)
        if first_s > cfg.max_leading_gap_sec:
            return None, "excessive_leading_gap"
        if duration is not None and duration > 0.0:
            if (duration - last_e) > cfg.max_trailing_gap_sec:
                return None, "excessive_trailing_gap"

        if len(words) >= 4:
            span = max(0.2, last_e - first_s)
            wps = len(words) / span
            if wps < cfg.min_words_per_sec or wps > cfg.max_words_per_sec:
                return None, "abnormal_speaking_rate"

    # Pad only the final word's `end` timestamp so `loader.py` (`last + 0.2s`) never clips
    # unreleased Vietnamese codas (`-p, -t, -c, -ch, -m, -n, -ng, -nh`) or falling tones,
    # without shifting any mid-utterance `0.5 * (prev["end"] + cur["start"])` cut point.
    padded_words = [dict(w) for w in words]
    if cfg.tail_pad_sec > 0.0 and padded_words[-1].get("end") is not None:
        raw_end = float(padded_words[-1]["end"])
        padded_end = raw_end + cfg.tail_pad_sec
        if duration is not None and duration > 0.0:
            padded_end = max(raw_end, min(duration, padded_end))
        padded_words[-1]["end"] = round(padded_end, 4)

    out = dict(entry)
    out["words"] = padded_words
    return out, "ok"


def align_entry_words_with_ipa(
    entry: dict[str, Any],
    mapper: SentenceContextIPAMapper,
    precomputed_ipa: str | None = None,
    filter_cfg: AlignmentFilterConfig | None = None,
) -> dict[str, Any] | None:
    """Update `entry['transcript']` and `entry['words'][k]['word']` with contextual IPA."""
    checked, _ = validate_and_pad_alignment(
        entry, filter_cfg if filter_cfg is not None else AlignmentFilterConfig()
    )
    if checked is None:
        return None
    words = checked["words"]

    norm_text = entry.get("norm_text")
    if not norm_text:
        raw_source = entry.get("raw_text") or entry.get("transcript", "")
        norm_text = clean_norm_text(mapper.normalizer.normalize(raw_source, punc_norm=True))

    full_ipa, unit_ipas = mapper.map_sentence(norm_text, full_ipa=precomputed_ipa)
    if not unit_ipas:
        return None

    units = extract_norm_units(norm_text)
    new_words: list[dict[str, Any]] = []

    if len(words) == len(unit_ipas):
        for w_entry, ipa_piece in zip(words, unit_ipas):
            updated = dict(w_entry)
            updated["orth_word"] = w_entry["word"]
            updated["word"] = ipa_piece
            new_words.append(updated)
    else:
        # `align_data.py` may drop tokens whose characters are outside the CTC vocab (e.g. digits).
        # Match aligned orthographic words greedily in order against `units`, merging skipped
        # neighbors' IPA into the adjacent aligned word so no spoken syllable is lost from text.
        u_idx = 0
        n_units = len(units)
        matched_indices: list[int] = []
        for w_entry in words:
            target_w = str(w_entry["word"]).strip().lower()
            found = None
            for scan in range(u_idx, n_units):
                if units[scan].word.lower() == target_w:
                    found = scan
                    break
            if found is None:
                return None
            matched_indices.append(found)
            u_idx = found + 1

        for k, w_entry in enumerate(words):
            start_u = 0 if k == 0 else matched_indices[k]
            end_u = n_units if k == len(words) - 1 else matched_indices[k + 1]
            merged_ipa = " ".join(unit_ipas[start_u:end_u])
            updated = dict(w_entry)
            updated["orth_word"] = w_entry["word"]
            updated["word"] = merged_ipa
            new_words.append(updated)

    joined_transcript = " ".join(w["word"] for w in new_words).strip()
    if not joined_transcript:
        return None

    out = dict(checked)
    out["words"] = new_words
    out["transcript"] = joined_transcript
    return out


def compute_recommended_params(
    train_count: int, valid_count: int, target_batch_size: int = 64
) -> dict[str, Any]:
    """Compute safe DataLoader & batch parameters for 1x A100 80GB VRAM (`world_size = 1`).

    `pocket-tts`'s `check_manifest_sizes` enforces:
    - `train_count // loader_procs >= num_bucket_batches * batch_size`
    - `valid_count >= batch_size`
    """
    batch_size = min(target_batch_size, max(1, valid_count), max(1, train_count))
    # Keep power-of-two friendly batch_size on Tensor Cores when clamped
    for candidate in (64, 32, 16, 8, 4, 2, 1):
        if candidate <= batch_size:
            batch_size = candidate
            break

    grad_accum_steps = max(1, (64 + batch_size - 1) // batch_size)

    loader_procs = 4
    num_bucket_batches = 5
    while loader_procs > 1 and (train_count // loader_procs) < num_bucket_batches * batch_size:
        loader_procs -= 1
    while num_bucket_batches > 1 and (train_count // loader_procs) < num_bucket_batches * batch_size:
        num_bucket_batches -= 1

    # Vocab size recommendation based on dataset scale
    if train_count >= 5000:
        vocab_size = 4000
    elif train_count >= 1000:
        vocab_size = 2000
    else:
        vocab_size = 1024

    return {
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": batch_size * grad_accum_steps,
        "loader_procs": loader_procs,
        "num_bucket_batches": num_bucket_batches,
        "num_valid_batches": min(50, max(1, valid_count // batch_size)),
        "recommended_vocab_size": vocab_size,
    }


def convert_aligned_manifest(
    input_jsonl: Path,
    output_jsonl: Path,
    mapper: SentenceContextIPAMapper,
    filter_cfg: AlignmentFilterConfig | None = None,
) -> list[str]:
    """Convert one aligned orthographic JSONL manifest into a `sea-g2p` IPA JSONL manifest."""
    active_filter = filter_cfg if filter_cfg is not None else AlignmentFilterConfig()
    raw_entries: list[dict[str, Any]] = []
    norm_texts: list[str] = []

    with open(input_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            norm_t = entry.get("norm_text")
            if not norm_t:
                src = entry.get("raw_text") or entry.get("transcript", "")
                norm_t = clean_norm_text(mapper.normalizer.normalize(src, punc_norm=True))
                entry["norm_text"] = norm_t
            else:
                entry["norm_text"] = clean_norm_text(norm_t)
            raw_entries.append(entry)
            norm_texts.append(entry["norm_text"])

    # Batch phonemize full sentences in Rust Rayon first
    batch_ipas = mapper.g2p.phonemize_batch(norm_texts, punc_norm=False) if norm_texts else []

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    kept_transcripts: list[str] = []
    drop_reasons: Counter[str] = Counter()

    with open(output_jsonl, "w", encoding="utf-8") as fout:
        for entry, full_ipa in zip(raw_entries, batch_ipas):
            checked, reason = validate_and_pad_alignment(entry, active_filter)
            if checked is None:
                drop_reasons[reason] += 1
                continue
            converted = align_entry_words_with_ipa(
                checked,
                mapper,
                precomputed_ipa=full_ipa,
                filter_cfg=AlignmentFilterConfig(enabled=False, tail_pad_sec=0.0),
            )
            if converted is None:
                drop_reasons["ipa_word_mismatch"] += 1
                continue
            fout.write(json.dumps(converted, ensure_ascii=False) + "\n")
            kept_transcripts.append(converted["transcript"])

    # Invalidate any stale precomputed Mimi latents manifest derived from an older `output_jsonl`
    # (`pocket-tts`'s `ensure_train_latents` only hashes Mimi weights, not manifest contents).
    stale_latents = output_jsonl.with_name(f"{output_jsonl.stem}_latents{output_jsonl.suffix}")
    stale_meta = stale_latents.with_suffix(".meta.json")
    stale_latents.unlink(missing_ok=True)
    stale_meta.unlink(missing_ok=True)

    dropped_total = sum(drop_reasons.values())
    logger.info(
        "Wrote %d IPA-aligned utterances to %s (dropped %d: %s)",
        len(kept_transcripts),
        output_jsonl,
        dropped_total,
        dict(drop_reasons) if drop_reasons else "none",
    )
    return kept_transcripts


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s %(levelname)s %(name)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-in",
        type=Path,
        default=Path("data/train_ortho_aligned.jsonl"),
        help="Input CTC-aligned orthographic training JSONL",
    )
    parser.add_argument(
        "--valid-in",
        type=Path,
        default=Path("data/valid_ortho_aligned.jsonl"),
        help="Input CTC-aligned orthographic validation JSONL",
    )
    parser.add_argument(
        "--train-out",
        type=Path,
        default=Path("data/train_aligned.jsonl"),
        help="Output IPA-aligned training JSONL for pocket-tts",
    )
    parser.add_argument(
        "--valid-out",
        type=Path,
        default=Path("data/valid_aligned.jsonl"),
        help="Output IPA-aligned validation JSONL for pocket-tts",
    )
    parser.add_argument(
        "--corpus-out",
        type=Path,
        default=Path("data/phoneme_corpus.txt"),
        help="Plain-text IPA corpus for SentencePiece tokenizer training",
    )
    parser.add_argument(
        "--params-out",
        type=Path,
        default=Path("data/recommended_training_params.json"),
        help="Output JSON with safe batch/bucket/vocab settings for this dataset size",
    )
    parser.add_argument(
        "--max-leading-gap",
        type=float,
        default=2.5,
        help="Drop utterances whose first aligned word starts later than this many seconds",
    )
    parser.add_argument(
        "--max-trailing-gap",
        type=float,
        default=2.5,
        help="Drop utterances with more than this many seconds of unaligned trailing audio",
    )
    parser.add_argument(
        "--tail-pad-sec",
        type=float,
        default=0.12,
        help="Extra tail padding (s) added to the final aligned word so Vietnamese codas are not clipped",
    )
    parser.add_argument(
        "--no-alignment-filter",
        action="store_true",
        help="Disable CTC timestamp quality filtering",
    )
    args = parser.parse_args()

    filter_cfg = AlignmentFilterConfig(
        enabled=not args.no_alignment_filter,
        max_leading_gap_sec=args.max_leading_gap,
        max_trailing_gap_sec=args.max_trailing_gap,
        tail_pad_sec=args.tail_pad_sec,
    )
    mapper = SentenceContextIPAMapper()
    train_texts = convert_aligned_manifest(args.train_in, args.train_out, mapper, filter_cfg)
    valid_texts = (
        convert_aligned_manifest(args.valid_in, args.valid_out, mapper, filter_cfg)
        if args.valid_in.exists()
        else []
    )

    if not train_texts:
        raise SystemExit(f"No valid training utterances produced from {args.train_in}")

    args.corpus_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.corpus_out, "w", encoding="utf-8") as f:
        for line in train_texts:
            f.write(line + "\n")

    rec = compute_recommended_params(len(train_texts), len(valid_texts))
    args.params_out.parent.mkdir(parents=True, exist_ok=True)
    args.params_out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    logger.info("Recommended A100 training params: %s", json.dumps(rec))


if __name__ == "__main__":
    main()
