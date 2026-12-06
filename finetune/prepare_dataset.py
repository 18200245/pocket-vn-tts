"""Prepare a multi-speaker Vietnamese TTS dataset for pocket-tts + sea-g2p fine-tuning.

Supported dataset inputs (`--input`):
1. A directory of speaker subdirectories (`<root>/<speaker_id>/*.wav` with matching `.txt` files,
   or `<root>/metadata.csv` / `<root>/transcripts.tsv`).
2. A `.jsonl`, `.csv`, or `.tsv` manifest with columns/keys:
   - audio path: `path`, `audio_path`, `audio`, `wav`, or `file`
   - transcript: `transcript`, `text`, `sentence`, or `normalized_text`
   - speaker (optional): `speaker`, `speaker_id`, `spk_id`, or `voice`

Outputs in `--output-dir`:
- `train_ortho.jsonl`: training manifest with clean orthographic `transcript` (for CTC forced
  alignment) and preserved `norm_text` (with `<en>...</en>` tags for `sea-g2p`).
- `valid_ortho.jsonl`: speaker-stratified validation manifest in the same format.
- `audit_report.json`: summary of `sea_g2p.Normalizer(lang="vi").audit()` across raw transcripts.
- `reference_voices.json`: cleanest reference clip (5-10s preferred) per speaker for voice export.
- `dataset_stats.json`: duration, speaker counts, and filtering summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sea_g2p import Normalizer

logger = logging.getLogger("prepare_dataset")

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus"}
PATH_KEYS = ("path", "audio_path", "audio", "wav", "file", "filename")
TEXT_KEYS = ("transcript", "text", "sentence", "raw_text")
SPEAKER_KEYS = ("speaker", "speaker_id", "spk_id", "spk", "voice")

RE_TOKEN = re.compile(r"(?i)(<en>.*?</en>)|(\w+(?:['\u2019]\w+)*)|([^\w\s])")
RE_TAG_CONTENT = re.compile(r"(\w+(?:['\u2019]\w+)*)|([^\w\s])")
RE_TAG_STRIP = re.compile(r"(?i)</?en>")
RE_LEADING_PUNCT = re.compile(r"^[.,!?;:\s]+")


@dataclass
class RawRecord:
    audio_path: Path
    raw_text: str
    speaker_id: str


@dataclass
class NormUnit:
    word: str
    explicit_en: bool
    punct: str


def extract_norm_units(norm_text: str) -> list[NormUnit]:
    """Parse `sea-g2p` normalized Vietnamese text into `(word, explicit_en, trailing_punct)` units."""
    cleaned = RE_LEADING_PUNCT.sub("", norm_text.strip())
    units: list[NormUnit] = []
    for match in RE_TOKEN.finditer(cleaned):
        en_block, word, punct = match.group(1), match.group(2), match.group(3)
        if en_block is not None:
            inner = RE_TAG_STRIP.sub("", en_block).strip()
            for sub in RE_TAG_CONTENT.finditer(inner):
                sub_word, sub_punct = sub.group(1), sub.group(2)
                if sub_word is not None:
                    units.append(NormUnit(word=sub_word, explicit_en=True, punct=""))
                elif sub_punct is not None and units:
                    units[-1].punct += sub_punct
        elif word is not None:
            units.append(NormUnit(word=word, explicit_en=False, punct=""))
        elif punct is not None and units:
            units[-1].punct += punct
    return units


def clean_norm_text(norm_text: str) -> str:
    """Strip stray leading punctuation produced when raw text begins with ellipsis or quotes."""
    return RE_LEADING_PUNCT.sub("", norm_text.strip()).strip()


def probe_audio_duration(path: Path) -> tuple[float, int, int]:
    """Return `(duration_sec, sample_rate, channels)` using soundfile, wave, or torchaudio."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                sr = wf.getframerate()
                ch = wf.getnchannels()
                if sr > 0 and frames > 0:
                    return frames / float(sr), sr, ch
        except wave.Error:
            pass

    try:
        import soundfile as sf

        info = sf.info(str(path))
        if info.samplerate > 0 and info.frames > 0:
            return info.frames / float(info.samplerate), info.samplerate, info.channels
    except Exception:
        pass

    try:
        import sphn

        wav, sr = sphn.read(str(path))
        ch = wav.shape[0] if wav.ndim > 1 else 1
        samples = wav.shape[-1]
        return samples / float(sr), int(sr), int(ch)
    except Exception:
        pass

    try:
        import torchaudio

        info = torchaudio.info(str(path))
        if info.sample_rate > 0 and info.num_frames > 0:
            return info.num_frames / float(info.sample_rate), info.sample_rate, info.num_channels
    except Exception as exc:
        raise RuntimeError(
            f"Cannot probe audio {path}: install `soundfile` or `sphn` ({exc})"
        ) from exc

    raise RuntimeError(f"Audio file {path} has zero duration or unreadable header")


def resample_to_24k_mono(src: Path, dst: Path) -> float:
    """Decode `src`, mix to mono, resample to 24 kHz PCM_16 WAV at `dst`, and return duration."""
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(str(src), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    target_sr = 24000
    if sr != target_sr:
        try:
            import scipy.signal
            from math import gcd

            g = gcd(int(sr), target_sr)
            mono = scipy.signal.resample_poly(mono, target_sr // g, int(sr) // g).astype(np.float32)
        except ImportError:
            import torch
            import torchaudio.functional as AF

            mono_t = torch.from_numpy(mono).unsqueeze(0)
            mono = AF.resample(mono_t, int(sr), target_sr).squeeze(0).numpy()

    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 0.999:
        mono = mono * (0.98 / peak)

    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), mono, target_sr, subtype="PCM_16")
    return len(mono) / float(target_sr)


def _pick_key(row: dict[str, Any], candidates: tuple[str, ...]) -> str | None:
    lower_map = {k.strip().lower(): k for k in row}
    for cand in candidates:
        if cand in lower_map:
            val = row[lower_map[cand]]
            if val is not None and str(val).strip():
                return str(val).strip()
    return None


def _resolve_audio_path(raw_path: str, base_dir: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    direct = base_dir / p
    if direct.exists():
        return direct.resolve()
    # Handle common singular/plural folder mismatches (e.g. manifest writes `wavs/x.wav`
    # while archive stores `wav/x.wav`, or vice versa).
    parts = p.parts
    if len(parts) >= 2 and parts[0].lower() in {"wav", "wavs", "audio", "clips"}:
        tail = Path(*parts[1:])
        for alt_dir in ("wav", "wavs", "audio", "clips"):
            cand = base_dir / alt_dir / tail
            if cand.exists():
                return cand.resolve()
    if p.suffix == "":
        for ext in (".wav", ".flac", ".mp3", ".ogg"):
            cand = base_dir / f"{raw_path}{ext}"
            if cand.exists():
                return cand.resolve()
            for alt_dir in ("wavs", "wav"):
                cand_sub = base_dir / alt_dir / f"{raw_path}{ext}"
                if cand_sub.exists():
                    return cand_sub.resolve()
    for alt_dir in ("wavs", "wav"):
        cand_sub = base_dir / alt_dir / p
        if cand_sub.exists():
            return cand_sub.resolve()
        cand_name = base_dir / alt_dir / p.name
        if cand_name.exists():
            return cand_name.resolve()
    return direct.resolve()


def _infer_speaker_from_path(
    audio_path: Path, root_dir: Path, default_speaker: str = "speaker_00"
) -> str:
    try:
        rel = audio_path.resolve().relative_to(root_dir.resolve())
        if len(rel.parts) >= 2 and rel.parts[0].lower() not in {"wav", "wavs", "audio", "clips"}:
            return rel.parts[0]
    except ValueError:
        pass
    if audio_path.parent.name.lower() not in {"wav", "wavs", "audio", "clips", ""}:
        return audio_path.parent.name
    return default_speaker


def load_raw_records(
    input_path: Path,
    audio_root: Path | None = None,
    default_speaker: str = "speaker_00",
) -> list[RawRecord]:
    """Load `(audio_path, raw_text, speaker_id)` from a manifest file or directory tree."""
    records: list[RawRecord] = []
    if input_path.is_file():
        base_dir = (audio_root or input_path.parent).resolve()
        suffix = input_path.suffix.lower()
        if suffix == ".jsonl":
            with open(input_path, encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    raw_audio = _pick_key(row, PATH_KEYS)
                    raw_text = _pick_key(row, TEXT_KEYS)
                    if not raw_audio or not raw_text:
                        logger.warning("Skipping %s:%d (missing path or text)", input_path, line_no)
                        continue
                    apath = _resolve_audio_path(raw_audio, base_dir)
                    spk = _pick_key(row, SPEAKER_KEYS) or _infer_speaker_from_path(
                        apath, base_dir, default_speaker=default_speaker
                    )
                    records.append(RawRecord(audio_path=apath, raw_text=raw_text, speaker_id=spk))
            return records

        delimiter = "\t" if suffix == ".tsv" else ","
        with open(input_path, encoding="utf-8-sig", newline="") as f:
            sample = f.read(4096)
            f.seek(0)
            sample_lines = [ln for ln in sample.splitlines() if ln.strip()]
            pipe_lines = sum(1 for ln in sample_lines if "|" in ln)
            if (
                suffix != ".tsv"
                and sample_lines
                and pipe_lines >= max(1, int(0.8 * len(sample_lines)))
            ):
                delimiter = "|"
            reader = csv.DictReader(f, delimiter=delimiter)
            if reader.fieldnames and any(
                k.strip().lower() in PATH_KEYS for k in reader.fieldnames if k
            ):
                for row in reader:
                    raw_audio = _pick_key(row, PATH_KEYS)
                    raw_text = _pick_key(row, TEXT_KEYS)
                    if not raw_audio or not raw_text:
                        continue
                    apath = _resolve_audio_path(raw_audio, base_dir)
                    spk = _pick_key(row, SPEAKER_KEYS) or _infer_speaker_from_path(
                        apath, base_dir, default_speaker=default_speaker
                    )
                    records.append(RawRecord(audio_path=apath, raw_text=raw_text, speaker_id=spk))
                return records

            # Headerless LJSpeech / VIVOS format: id|text or id|speaker|text
            f.seek(0)
            plain_reader = csv.reader(f, delimiter=delimiter)
            for parts in plain_reader:
                parts = [p.strip() for p in parts if p is not None]
                if len(parts) < 2:
                    continue
                raw_audio = parts[0]
                if len(parts) >= 3 and not Path(parts[1]).suffix:
                    spk_hint: str | None = parts[1]
                    raw_text = parts[2]
                else:
                    spk_hint = None
                    raw_text = parts[-1]
                apath = _resolve_audio_path(raw_audio, base_dir)
                spk = spk_hint or _infer_speaker_from_path(
                    apath, base_dir, default_speaker=default_speaker
                )
                records.append(RawRecord(audio_path=apath, raw_text=raw_text, speaker_id=spk))
        return records

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    # Check if directory holds a top-level manifest file first
    for manifest_name in ("metadata.jsonl", "train.jsonl", "metadata.csv", "transcripts.tsv"):
        candidate = input_path / manifest_name
        if candidate.is_file():
            return load_raw_records(
                candidate, audio_root=audio_root or input_path, default_speaker=default_speaker
            )

    # Otherwise walk directory for audio files paired with `.txt` transcripts
    base_dir = (audio_root or input_path).resolve()
    for audio_file in sorted(input_path.rglob("*")):
        if not audio_file.is_file() or audio_file.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        txt_file = audio_file.with_suffix(".txt")
        if not txt_file.is_file():
            continue
        raw_text = txt_file.read_text(encoding="utf-8").strip()
        if not raw_text:
            continue
        spk = _infer_speaker_from_path(audio_file, base_dir, default_speaker=default_speaker)
        records.append(RawRecord(audio_path=audio_file.resolve(), raw_text=raw_text, speaker_id=spk))
    return records


def select_reference_voices(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick one clean reference clip per speaker (preferring 5.0-10.0s, else closest to 6.0s)."""
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_speaker[entry["speaker_id"]].append(entry)

    speakers_out: dict[str, dict[str, Any]] = {}
    for spk in sorted(by_speaker):
        pool = by_speaker[spk]
        ideal = [e for e in pool if 4.5 <= e["duration"] <= 10.0]
        chosen_pool = ideal if ideal else [e for e in pool if e["duration"] >= 2.0] or pool
        best = min(chosen_pool, key=lambda e: abs(e["duration"] - 6.5))
        speakers_out[spk] = {
            "path": best["path"],
            "duration": round(float(best["duration"]), 3),
            "transcript": best.get("raw_text", best["transcript"]),
        }

    # Default voice: pick from the speaker with the most training data
    largest_speaker = max(by_speaker, key=lambda s: len(by_speaker[s])) if by_speaker else None
    default_voice = speakers_out[largest_speaker] if largest_speaker else None
    return {
        "default_speaker": largest_speaker,
        "default": default_voice,
        "speakers": speakers_out,
    }


def stratified_split(
    entries: list[dict[str, Any]],
    valid_ratio: float = 0.02,
    min_valid: int = 64,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split entries into `(train, valid)` stratified across speakers."""
    if len(entries) <= 1:
        return list(entries), list(entries)

    rng = random.Random(seed)
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_speaker[entry["speaker_id"]].append(entry)

    train: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []

    total = len(entries)
    # Never let validation take more than 25% of small datasets
    target_valid = min(max(int(round(total * valid_ratio)), min_valid), max(1, total // 4))

    speakers = sorted(by_speaker.keys())
    for spk in speakers:
        items = list(by_speaker[spk])
        rng.shuffle(items)
        if len(items) == 1:
            train.extend(items)
            continue
        k = max(1, int(round(len(items) * (target_valid / float(total)))))
        k = min(k, len(items) - 1)
        valid.extend(items[:k])
        train.extend(items[k:])

    # Top up validation from speakers with extra train samples if still below target_valid
    if len(valid) < target_valid and len(train) > target_valid:
        rng.shuffle(train)
        needed = min(target_valid - len(valid), len(train) - 1)
        valid.extend(train[:needed])
        train = train[needed:]

    rng.shuffle(train)
    rng.shuffle(valid)
    return train, valid


def prepare_dataset(
    input_path: Path,
    output_dir: Path,
    audio_root: Path | None = None,
    default_speaker: str = "speaker_00",
    min_duration: float = 2.2,
    max_duration: float = 30.0,
    valid_ratio: float = 0.02,
    min_valid: int = 64,
    resample_24k: bool = False,
    resampled_audio_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full Vietnamese dataset auditing, normalization, filtering, and stratified splitting."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_records = load_raw_records(
        input_path, audio_root=audio_root, default_speaker=default_speaker
    )
    if not raw_records:
        raise ValueError(f"No valid (audio, transcript) records found in {input_path}")

    normalizer = Normalizer(lang="vi")

    # Step 1: Audit raw texts for unmapped symbols before normalization drops them
    unmapped_counter: Counter[str] = Counter()
    audit_examples: dict[str, str] = {}
    audited_with_issues = 0
    for rec in raw_records:
        bad_chars = normalizer.audit(rec.raw_text)
        if bad_chars:
            audited_with_issues += 1
            for ch in bad_chars:
                unmapped_counter[ch] += 1
                audit_examples.setdefault(ch, rec.raw_text[:160])

    # Step 2: Normalize all transcripts in parallel using sea-g2p's Rayon batch API
    raw_texts = [r.raw_text for r in raw_records]
    norm_texts = normalizer.normalize_batch(raw_texts, punc_norm=True)

    # Step 3: Filter audio files and build manifest entries
    skipped = Counter()
    valid_entries: list[dict[str, Any]] = []
    resample_root = resampled_audio_dir or (output_dir / "wavs_24k")

    for idx, (rec, norm_raw) in enumerate(zip(raw_records, norm_texts)):
        if not rec.audio_path.is_file():
            skipped["missing_audio"] += 1
            continue

        norm_text = clean_norm_text(norm_raw)
        units = extract_norm_units(norm_text)
        if len(units) < 2:
            # pocket-tts cuts between two aligned words (voice prompt before, target after)
            skipped["too_few_words"] += 1
            continue

        try:
            duration, sr, channels = probe_audio_duration(rec.audio_path)
        except Exception as exc:
            logger.warning("Unreadable audio %s: %s", rec.audio_path, exc)
            skipped["unreadable_audio"] += 1
            continue

        if duration < min_duration:
            skipped["too_short"] += 1
            continue
        if duration > max_duration:
            skipped["too_long"] += 1
            continue

        final_audio_path = rec.audio_path
        if resample_24k and (sr != 24000 or channels != 1 or rec.audio_path.suffix.lower() != ".wav"):
            rel_name = f"{rec.speaker_id}_{idx:07d}.wav"
            dst_wav = resample_root / rec.speaker_id / rel_name
            duration = resample_to_24k_mono(rec.audio_path, dst_wav)
            final_audio_path = dst_wav.resolve()

        align_transcript = " ".join(u.word for u in units)
        valid_entries.append(
            {
                "path": str(final_audio_path),
                "duration": round(float(duration), 4),
                "transcript": align_transcript,
                "norm_text": norm_text,
                "speaker_id": rec.speaker_id,
                "raw_text": rec.raw_text,
            }
        )

    if not valid_entries:
        raise ValueError(
            f"All {len(raw_records)} records were filtered out ({dict(skipped)}). "
            "Check audio paths and --min-duration / --max-duration."
        )

    train_entries, val_entries = stratified_split(
        valid_entries, valid_ratio=valid_ratio, min_valid=min_valid, seed=seed
    )
    references = select_reference_voices(train_entries or valid_entries)

    train_path = output_dir / "train_ortho.jsonl"
    valid_path = output_dir / "valid_ortho.jsonl"
    for path, subset in ((train_path, train_entries), (valid_path, val_entries)):
        with open(path, "w", encoding="utf-8") as f:
            for item in subset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    audit_report = {
        "total_records": len(raw_records),
        "records_with_unmapped_chars": audited_with_issues,
        "unmapped_char_counts": dict(unmapped_counter.most_common(100)),
        "examples": audit_examples,
    }
    (output_dir / "audit_report.json").write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "reference_voices.json").write_text(
        json.dumps(references, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    speaker_hours: dict[str, float] = defaultdict(float)
    for e in valid_entries:
        speaker_hours[e["speaker_id"]] += e["duration"] / 3600.0

    stats = {
        "input_records": len(raw_records),
        "kept_records": len(valid_entries),
        "train_records": len(train_entries),
        "valid_records": len(val_entries),
        "total_hours": round(sum(e["duration"] for e in valid_entries) / 3600.0, 3),
        "train_hours": round(sum(e["duration"] for e in train_entries) / 3600.0, 3),
        "valid_hours": round(sum(e["duration"] for e in val_entries) / 3600.0, 3),
        "num_speakers": len(speaker_hours),
        "skipped": dict(skipped),
        "train_ortho_jsonl": str(train_path),
        "valid_ortho_jsonl": str(valid_path),
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Prepared dataset: %s", json.dumps(stats, ensure_ascii=False))
    return stats


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s %(levelname)s %(name)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Dataset root directory or manifest (.jsonl, .csv, .tsv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory to write train_ortho.jsonl, valid_ortho.jsonl, and reports",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=None,
        help="Optional base directory for relative audio paths in manifests",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=2.2,
        help="Minimum clip duration in seconds (pocket-tts cuts need >= 1.0s on each side)",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=30.0,
        help="Maximum clip duration in seconds",
    )
    parser.add_argument(
        "--valid-ratio",
        type=float,
        default=0.02,
        help="Validation split fraction per speaker",
    )
    parser.add_argument(
        "--min-valid",
        type=int,
        default=64,
        help="Minimum validation utterances (must be >= batch_size for 1 GPU)",
    )
    parser.add_argument(
        "--resample-24k",
        action="store_true",
        help="Convert non-24kHz or multi-channel audio files into 24kHz mono PCM_16 WAVs",
    )
    parser.add_argument(
        "--resampled-audio-dir",
        type=Path,
        default=None,
        help="Output folder for resampled 24kHz WAVs (default: <output-dir>/wavs_24k)",
    )
    parser.add_argument(
        "--default-speaker",
        type=str,
        default="speaker_00",
        help="Speaker ID to use when manifest/folder has no speaker column (e.g. `giongnunhe`)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_dataset(
        input_path=args.input,
        output_dir=args.output_dir,
        audio_root=args.audio_root,
        default_speaker=args.default_speaker,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        valid_ratio=args.valid_ratio,
        min_valid=args.min_valid,
        resample_24k=args.resample_24k,
        resampled_audio_dir=args.resampled_audio_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
