"""Synthesize Vietnamese (+ English code-switching) speech with `sea-g2p` + `xn-ptts`.

Usage examples:
1. Native Rust CLI (`sea-g2p-rs` linked directly into `ptts` via `--lang vi`):
   cargo run --release -p ptts --bin ptts --features cli -- --model ./my_vi_model --lang vi --voice default "Xin chào Việt Nam!" -o out.wav

2. Using the `ptts` Python bindings (`maturin develop --manifest-path ptts-pyo3/Cargo.toml`):
   python -m finetune.infer_vi --model ./my_vi_model --voice default "Xin chào Việt Nam!" -o out.wav

3. Cloning a new speaker directly from a 3-10s WAV sample:
   python -m finetune.infer_vi --model ./my_vi_model --voice sample_speaker.wav "Đặt lịch họp lúc 9h30 nhé." -o out.wav

4. Print the converted `sea-g2p` IPA string only (no model needed):
   python -m finetune.infer_vi --ipa-only "Bạn Nam gửi 500k vào tài khoản VietinBank."
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from sea_g2p import SEAPipeline

RE_LEADING_PUNCT = re.compile(r"^[.,!?;:\s]+")
RE_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")
RE_CLAUSE_SPLIT = re.compile(r"(?<=[,;:–—])\s+")


def split_vietnamese_clauses(text: str, max_words: int = 16) -> list[tuple[str, bool]]:
    """Split Vietnamese prose into `(segment_text, is_sentence_end)` chunks of at most `max_words`.

    Preserves trailing comma/semicolon on mid-sentence clauses so `prepare_text_prompt` does not
    append a premature full stop `.`, preventing attention overflow on long multi-clause prose.
    """
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    if max_words <= 0:
        return [(cleaned, True)]

    out: list[tuple[str, bool]] = []
    for sent in RE_SENTENCE_SPLIT.split(cleaned):
        sent = sent.strip()
        if not sent:
            continue
        words = sent.split()
        if len(words) <= max_words:
            out.append((sent, True))
            continue

        clauses = [c.strip() for c in RE_CLAUSE_SPLIT.split(sent) if c.strip()]
        buf: list[str] = []
        buf_words = 0
        for idx, clause in enumerate(clauses):
            c_words = clause.split()
            is_last_clause = idx == len(clauses) - 1
            if buf and (buf_words + len(c_words) > max_words):
                out.append((" ".join(buf), False))
                buf = []
                buf_words = 0

            if len(c_words) > max_words:
                # Hard-wrap an unpunctuated run of words exceeding max_words
                if buf:
                    out.append((" ".join(buf), False))
                    buf = []
                    buf_words = 0
                for start in range(0, len(c_words), max_words):
                    piece = " ".join(c_words[start : start + max_words])
                    at_end = is_last_clause and (start + max_words >= len(c_words))
                    if not at_end and not piece.endswith((",", ";", ":", ".", "!", "?")):
                        piece += ","
                    out.append((piece, at_end))
            else:
                buf.append(clause)
                buf_words += len(c_words)

        if buf:
            out.append((" ".join(buf), True))
    return out


def text_to_vi_ipa(text: str, pipeline: SEAPipeline | None = None) -> str:
    """Normalize and phonemize raw Vietnamese (+ English) text into `sea-g2p` IPA."""
    raw = text.strip()
    if not raw:
        raise ValueError("Input text is empty")

    pipe = pipeline or SEAPipeline(lang="vi")
    paragraphs = [p.strip() for p in re.split(r"[\r\n]+", raw) if p.strip()]
    ipas = pipe.run(paragraphs, punc_norm=True)
    cleaned = [RE_LEADING_PUNCT.sub("", s).strip() for s in ipas]
    joined = " ".join(s for s in cleaned if s)
    if not joined:
        raise ValueError(f"Text produced no spoken IPA tokens after normalization: {text!r}")
    return joined


def write_pcm_f32_wav(path: Path, pcm: np.ndarray, sample_rate: int = 24000) -> None:
    """Write mono float32 PCM `[-1.0, 1.0]` as a 16-bit PCM WAV file."""
    clipped = np.clip(np.asarray(pcm, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).round().astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


class VietnameseTTS:
    """High-level Vietnamese TTS wrapper over `sea-g2p` and `ptts` (Python bindings)."""

    def __init__(
        self,
        model: str | Path,
        device: str = "auto",
        quant: str = "f32",
        temperature: float = 0.3,
        cfg_coef: float | None = 1.0,
        eos_threshold: float | None = -1.5,
        max_tokens_per_chunk: int | None = 50,
    ) -> None:
        import ptts  # Built from `ptts-pyo3`

        self.pipeline = SEAPipeline(lang="vi")
        kwargs: dict[str, Any] = {
            "model": str(model),
            "lang": "none",  # Mandatory: hand sea-g2p IPA straight to tokenizer
            "voice_catalog": "",  # Disable English Phonon voice catalog
            "device": device,
            "quant": quant,
            "temperature": temperature,
        }
        if cfg_coef is not None:
            kwargs["cfg_coef"] = cfg_coef
        if eos_threshold is not None:
            kwargs["eos_threshold"] = eos_threshold
        if max_tokens_per_chunk is not None:
            kwargs["max_tokens_per_chunk"] = max_tokens_per_chunk
        self.tts = ptts.TTS(**kwargs)

    @property
    def sample_rate(self) -> int:
        return int(self.tts.sample_rate)

    @property
    def voices(self) -> list[str]:
        return list(self.tts.voices)

    def phonemize(self, text: str) -> str:
        return text_to_vi_ipa(text, self.pipeline)

    def say(
        self,
        text: str,
        voice: str | Path | None = None,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        ipa = self.phonemize(text)
        opts: dict[str, Any] = {}
        if voice is not None:
            v_path = Path(voice)
            if v_path.is_file() and v_path.suffix.lower() != ".safetensors":
                import soundfile as sf

                wav_np, sr = sf.read(str(v_path), dtype="float32", always_2d=True)
                mono = wav_np.mean(axis=1)
                target_sr = int(self.tts.voice_prompt_sample_rate)
                if sr != target_sr:
                    from math import gcd
                    import scipy.signal

                    g = gcd(int(sr), target_sr)
                    mono = scipy.signal.resample_poly(mono, target_sr // g, int(sr) // g).astype(
                        np.float32
                    )
                self.tts.clone_voice("custom_cloned", mono)
                opts["voice"] = "custom_cloned"
            elif v_path.is_file() and v_path.suffix.lower() == ".safetensors":
                self.tts.add_voice("custom_emb", str(v_path))
                opts["voice"] = "custom_emb"
            else:
                opts["voice"] = str(voice)
        if temperature is not None:
            opts["temperature"] = temperature
        if seed is not None:
            opts["seed"] = seed
        return np.asarray(self.tts.synth(ipa, **opts), dtype=np.float32)


def run_cli_backend(
    ptts_bin: str,
    model: str,
    text_or_ipa: str,
    output: Path,
    lang: str = "none",
    voice: str | None = None,
    device: str = "auto",
    quant: str | None = None,
    temperature: float = 0.3,
    cfg_coef: float | None = None,
    seed: int | None = None,
) -> None:
    cmd = [
        ptts_bin,
        "--model",
        model,
        "--lang",
        lang,
        "--voice-catalog",
        "",
        "--device",
        device,
        "--temperature",
        str(temperature),
        "-o",
        str(output),
    ]
    if voice:
        cmd.extend(["--voice", voice])
    if quant:
        cmd.extend(["--quant", quant])
    if cfg_coef is not None:
        cmd.extend(["--cfg-coef", str(cfg_coef)])
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    cmd.append(text_or_ipa)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="Raw Vietnamese (+ English) text to synthesize")
    parser.add_argument("--model", default="./my_vi_model", help="Path to exported xn-ptts model")
    parser.add_argument("-o", "--output", type=Path, default=Path("out_vi.wav"))
    parser.add_argument(
        "-v",
        "--voice",
        default=None,
        help="Speaker name in `voices/`, path to `.safetensors` voice, or path to WAV to clone",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "vulkan", "metal"])
    parser.add_argument("--quant", default="f32", help="Weight quantization, e.g. `f32` or `q8_0`")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument(
        "--cfg-coef",
        type=float,
        default=1.0,
        help="CFG coefficient (1.0 recommended for 6L models; 1.5 only if trained with voice_dropout > 0)",
    )
    parser.add_argument(
        "--eos-threshold",
        type=float,
        default=-1.5,
        help="EOS logit threshold (-1.5 prevents premature cutoffs at commas)",
    )
    parser.add_argument(
        "--max-tokens-per-chunk",
        type=int,
        default=50,
        help="Max tokens per chunk before auto-splitting long sentences at commas",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--backend",
        choices=["auto", "python", "cli"],
        default="auto",
        help="Use `ptts` Python wheel or `ptts` Rust CLI binary",
    )
    parser.add_argument("--ptts-bin", default=None, help="Explicit path to compiled `ptts` CLI")
    parser.add_argument(
        "--native-g2p",
        action="store_true",
        help="Let Rust `xn-ptts` run native `sea-g2p-rs` (`--lang vi`) instead of Python `sea_g2p`",
    )
    parser.add_argument(
        "--ipa-only",
        action="store_true",
        help="Only print the `sea-g2p` IPA phoneme string and exit",
    )
    args = parser.parse_args()

    if args.ipa_only:
        print(text_to_vi_ipa(args.text))
        return

    ipa = None if args.native_g2p else text_to_vi_ipa(args.text)
    if ipa is not None:
        print(f"[sea-g2p IPA] {ipa}")
    backend = args.backend
    if backend == "auto":
        try:
            import ptts as _ptts  # noqa: F401

            backend = "python"
        except ImportError:
            backend = "cli"

    if backend == "python":
        if args.native_g2p:
            import ptts

            kwargs: dict[str, Any] = {
                "model": str(args.model),
                "lang": "vi",
                "voice_catalog": "",
                "device": args.device,
                "quant": args.quant,
                "temperature": args.temperature,
            }
            if args.cfg_coef is not None:
                kwargs["cfg_coef"] = args.cfg_coef
            if args.eos_threshold is not None:
                kwargs["eos_threshold"] = args.eos_threshold
            if args.max_tokens_per_chunk is not None:
                kwargs["max_tokens_per_chunk"] = args.max_tokens_per_chunk
            tts = ptts.TTS(**kwargs)
            say_opts: dict[str, Any] = {}
            if args.voice:
                say_opts["voice"] = args.voice
            if args.seed is not None:
                say_opts["seed"] = args.seed
            pcm = np.asarray(tts.synth(args.text, **say_opts), dtype=np.float32)
            sr = int(tts.sample_rate)
        else:
            engine = VietnameseTTS(
                model=args.model,
                device=args.device,
                quant=args.quant,
                temperature=args.temperature,
                cfg_coef=args.cfg_coef,
                eos_threshold=args.eos_threshold,
                max_tokens_per_chunk=args.max_tokens_per_chunk,
            )
            pcm = engine.say(args.text, voice=args.voice, seed=args.seed)
            sr = engine.sample_rate
        write_pcm_f32_wav(args.output, pcm, sample_rate=sr)
        duration = len(pcm) / float(sr)
        print(f"Wrote {args.output} ({duration:.2f}s at {sr}Hz)")
        return

    ptts_bin = args.ptts_bin or shutil.which("ptts")
    if not ptts_bin:
        raise SystemExit(
            "Neither Python `ptts` wheel nor `ptts` CLI binary found on PATH.\n"
            "Build one with:\n"
            "  cargo build --release -p ptts --bin ptts --features cli\n"
            "or:\n"
            "  maturin develop --release --manifest-path ptts-pyo3/Cargo.toml"
        )
    run_cli_backend(
        ptts_bin=ptts_bin,
        model=args.model,
        text_or_ipa=args.text if args.native_g2p else str(ipa),
        output=args.output,
        lang="vi" if args.native_g2p else "none",
        voice=args.voice,
        device=args.device,
        quant=args.quant if args.quant != "f32" else None,
        temperature=args.temperature,
        cfg_coef=args.cfg_coef,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
