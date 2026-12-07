"""Train a SentencePiece Unigram tokenizer on `sea-g2p` Vietnamese IPA and export `tokenizer.json`.

Key invariants enforced by this script:
1. `user_defined_symbols=[".", "!", "?", ",", ";", ":"]` prevents SentencePiece Unigram from fusing
   IPA length/tone symbols (`ː`, `ɜ`, `2`, `4`, `5`, `6`) with sentence or clause punctuation,
   which `xn-ptts`'s `split_into_best_sentences_with` and `plan::fit` rely on.
2. `split_by_unicode_script=False`, `split_by_number=False`, `split_digits=False`, and
   `max_sentencepiece_length=16` keep whole Vietnamese IPA syllables intact (e.g. `▁tʃˈaː2w`,
   `▁tʃˈu2ŋ`, `▁bˈiɛ4n`) instead of shattering every syllable across `Latin <-> Common (ˈ, ː) <->
   Number (2, 4, 5, 6)` boundaries into ~5.2 micro-tokens per word.
3. Control and `<unk>` tokens are prefixed with `\\u0000` in the Hugging Face `tokenizer.json`
   (matching `scripts/convert-tokenizer.py`) and verified to produce 100% identical token IDs to
   SentencePiece across IPA, English code-switching, punctuation, and whitespace edge cases.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path

import sentencepiece as spm
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteFallback, Fuse, Metaspace as MetaspaceDecoder
from tokenizers.decoders import Sequence as DecoderSequence
from tokenizers.models import Unigram
from tokenizers.normalizers import Prepend
from tokenizers.pre_tokenizers import Metaspace

logger = logging.getLogger("train_vi_tokenizer")

SENTINEL = "\u0000"
PUNCT_USER_SYMBOLS = [".", "!", "?", ",", ";", ":"]

DEFAULT_IPA_CHECKS = [
    "",
    " ",
    "  sˈin tʃˈaː2w  ",
    " sˈin tʃˈaː2w vˈiɛ6t̪ nˈaːm!",
    "ɗˈa6t̪ lˈi6c hˈɔ6p vˌəːɜj tˈiːm dˈɛv ɲˈɛɜ.",
    "bˈaː6n nˈaːm ɣˈy4j nˈam tʃˈam kˈaː vˈaː2w t̪ˈaː2j xwˈaː4n vˈi ˈɛtɪn bˈæŋk.",
    "ˈe-ɲ tʃˌɔ ˈɛm hˈɔ4j ˈeɪ ˈaɪ nˈa2j kˈɔɜ tʃˈa6j tʃˈen dʒˈiː pˈiː jˈuː ˈaː mˈo6t̪ tʃˈam xˌoŋ?",
    "tˈuːn.",
    "dʒˈiː.",
    "zˈaːɜ.",
    "mˈo6t̪.",
]


def iter_corpus_lines(paths: list[Path]) -> Iterator[str]:
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    text = str(json.loads(line).get("transcript", "")).strip()
                else:
                    text = line
                if text:
                    yield text.replace("\n", " ").replace("\r", " ")


def convert_sp_to_hf_json(
    model_path: Path,
    json_path: Path,
    extra_check_texts: list[str] | None = None,
) -> int:
    """Convert SentencePiece `.model` to HuggingFace `tokenizer.json` and assert 100% parity."""
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    piece_size = sp.get_piece_size()
    control = {i for i in range(piece_size) if sp.is_control(i) or sp.is_unknown(i)}
    vocab = [
        ((SENTINEL if i in control else "") + sp.id_to_piece(i), sp.get_score(i))
        for i in range(piece_size)
    ]

    tokenizer = Tokenizer(Unigram(vocab, unk_id=sp.unk_id(), byte_fallback=True))
    tokenizer.normalizer = Prepend(prepend="▁")
    tokenizer.pre_tokenizer = Metaspace(prepend_scheme="always")
    tokenizer.decoder = DecoderSequence(
        [MetaspaceDecoder(prepend_scheme="always"), ByteFallback(), Fuse()]
    )
    for i in sorted(control):
        tokenizer.add_special_tokens([AddedToken(SENTINEL + sp.id_to_piece(i), special=True)])

    control_pieces = [sp.id_to_piece(i) for i in sorted(control)]
    checks = list(DEFAULT_IPA_CHECKS)
    if extra_check_texts:
        checks.extend(extra_check_texts[:200])
    for cp in control_pieces:
        checks.append(cp)
        checks.append(f"sˈin {cp} tʃˈaː2w.")

    mismatches: list[tuple[str, list[int], list[int]]] = []
    for text in checks:
        sp_ids = sp.encode(text, out_type=int)
        hf_ids = tokenizer.encode(text).ids
        if sp_ids != hf_ids:
            mismatches.append((text, sp_ids, hf_ids))

    if mismatches:
        sample_err = "; ".join(
            f"{t!r}: sp={s[:8]} vs hf={h[:8]}" for t, s, h in mismatches[:3]
        )
        raise RuntimeError(
            f"Tokenizer parity check failed on {len(mismatches)}/{len(checks)} strings: {sample_err}"
        )

    # Verify standalone terminal & clause punctuation tokens for xn-ptts sentence/clause splitting
    for probe in ("zˈaːɜ. ɗˈa6t̪!", "dʒˈiː? vˈiɛ6t̪.", "bˈiɛ4n mˈəɪ, sˈɔɜŋ kˈaː4; t̪ˈy2ŋ:"):
        ids = tokenizer.encode(probe).ids
        decoded_pieces = [tokenizer.decode([tid]).strip() for tid in ids]
        for mark in (".", "!", "?", ",", ";", ":"):
            if mark in probe and mark not in decoded_pieces:
                raise RuntimeError(
                    f"Punctuation mark {mark!r} fused with an adjacent IPA token in {probe!r}: "
                    f"decoded pieces = {decoded_pieces}"
                )

    json_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(json_path))
    return tokenizer.get_vocab_size()


def measure_tokens_per_word(tokenizer: Tokenizer, texts: list[str]) -> float:
    """Compute average tokens per whitespace-separated word across non-empty `texts`."""
    total_tokens = 0
    total_words = 0
    for line in texts:
        words = line.split()
        if not words:
            continue
        total_words += len(words)
        total_tokens += len(tokenizer.encode(line).ids)
    return (total_tokens / float(total_words)) if total_words > 0 else 0.0


def train_vi_tokenizer(
    inputs: list[Path],
    output_prefix: Path,
    vocab_size: int = 4000,
    json_out: Path | None = None,
    auto_vocab_backoff: bool = True,
) -> tuple[Path, Path, int]:
    """Train SentencePiece `.model` + HuggingFace `tokenizer.json` and return `(sp_path, json_path, vocab_size)`."""
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    sampled_lines: list[str] = []

    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", suffix=".txt", delete=False
    ) as tmp:
        count = 0
        for text in iter_corpus_lines(inputs):
            tmp.write(text + "\n")
            if len(sampled_lines) < 200:
                sampled_lines.append(text)
            count += 1
        corpus_file = Path(tmp.name)

    if count == 0:
        corpus_file.unlink(missing_ok=True)
        raise ValueError(f"No non-empty transcripts found in {inputs}")

    trained_vocab = None
    last_err: Exception | None = None
    cand_vocab = vocab_size
    try:
        for _ in range(6):
            try:
                spm.SentencePieceTrainer.train(
                    input=str(corpus_file),
                    model_prefix=str(output_prefix),
                    vocab_size=cand_vocab,
                    character_coverage=1.0,
                    model_type="unigram",
                    user_defined_symbols=PUNCT_USER_SYMBOLS,
                    normalization_rule_name="identity",
                    remove_extra_whitespaces=False,
                    max_sentencepiece_length=16,
                    split_by_unicode_script=False,
                    split_by_number=False,
                    split_digits=False,
                    allow_whitespace_only_pieces=True,
                    byte_fallback=True,
                    pad_id=3,
                    input_sentence_size=10_000_000,
                    shuffle_input_sentence=True,
                )
                trained_vocab = cand_vocab
                if cand_vocab != vocab_size:
                    logger.warning(
                        "Corpus too small for vocab_size=%d; backed off to vocab_size=%d "
                        "(set lookup_table.n_bins=%d)",
                        vocab_size,
                        cand_vocab,
                        cand_vocab,
                    )
                break
            except RuntimeError as err:
                last_err = err
                msg = str(err)
                if "Vocabulary size too high" not in msg or not auto_vocab_backoff:
                    raise
                m = re.search(r"<=\s*(\d+)", msg)
                next_vocab = int(m.group(1)) if m else (cand_vocab // 2)
                if next_vocab >= cand_vocab or next_vocab < 32:
                    raise
                cand_vocab = next_vocab
    finally:
        corpus_file.unlink(missing_ok=True)

    if trained_vocab is None:
        raise RuntimeError(f"Failed to train SentencePiece tokenizer: {last_err}")

    sp_model_path = Path(f"{output_prefix}.model")
    hf_json_path = json_out or output_prefix.with_name("tokenizer.json")
    actual_vocab = convert_sp_to_hf_json(
        sp_model_path, hf_json_path, extra_check_texts=sampled_lines
    )
    if actual_vocab != trained_vocab:
        raise RuntimeError(
            f"Expected vocab_size={trained_vocab}, got {actual_vocab} in {hf_json_path}"
        )

    hf_tok = Tokenizer.from_file(str(hf_json_path))
    tok_per_word = measure_tokens_per_word(hf_tok, sampled_lines)
    logger.info(
        "Trained Vietnamese syllable-aware IPA tokenizer on %d utterances: %s & %s "
        "(vocab_size=%d, avg_tokens_per_word=%.2f)",
        count,
        sp_model_path,
        hf_json_path,
        actual_vocab,
        tok_per_word,
    )
    return sp_model_path, hf_json_path, actual_vocab


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s %(levelname)s %(name)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input `phoneme_corpus.txt` or aligned `.jsonl` manifest(s)",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("data/tokenizer"),
        help="Prefix for `<prefix>.model` and `<prefix>.vocab`",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("data/tokenizer.json"),
        help="Output HuggingFace `tokenizer.json` path (used by both pocket-tts and xn-ptts)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=4000,
        help="Vocabulary size (`lookup_table.n_bins` must match this exact value)",
    )
    parser.add_argument(
        "--strict-vocab-size",
        action="store_true",
        help="Fail instead of backing off if the corpus is too small for --vocab-size",
    )
    args = parser.parse_args()

    train_vi_tokenizer(
        inputs=args.inputs,
        output_prefix=args.output_prefix,
        vocab_size=args.vocab_size,
        json_out=args.json_out,
        auto_vocab_backoff=not args.strict_vocab_size,
    )


if __name__ == "__main__":
    main()
