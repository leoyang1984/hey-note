#!/usr/bin/env python3
"""Idempotently download Sherpa-ONNX models for hey-note and build hey_note_keywords.txt."""

from pathlib import Path
import subprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

KWS_ARCHIVE = "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2"
KWS_DIR_NAME = "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"
KWS_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/{KWS_ARCHIVE}"

VAD_NAME = "silero_vad.onnx"
VAD_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{VAD_NAME}"

STT_ARCHIVE = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
STT_DIR_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
STT_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{STT_ARCHIVE}"

KEYWORDS_FILE = MODELS_DIR / "hey_note_keywords.txt"


def download_file(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    print(f"Downloading {dest.name}...", flush=True)
    subprocess.run(
        ["curl", "-fL", "--progress-bar", "--retry", "3", "-o", str(tmp), url],
        check=True,
    )
    tmp.replace(dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"Downloaded {dest.name} ({size_mb:.1f} MB)", flush=True)


def ensure_tarball(url: str, archive_name: str, dir_name: str) -> Path:
    target_dir = MODELS_DIR / dir_name
    if target_dir.is_dir() and any(target_dir.glob("*.onnx")):
        print(f"Already present: {dir_name}", flush=True)
        return target_dir
    archive_path = MODELS_DIR / archive_name
    if not archive_path.is_file():
        download_file(url, archive_path)
    print(f"Extracting {archive_name}...", flush=True)
    subprocess.run(
        ["tar", "-xf", str(archive_path), "-C", str(MODELS_DIR)],
        check=True,
    )
    archive_path.unlink(missing_ok=True)
    if not target_dir.is_dir():
        raise RuntimeError(f"Expected directory missing after extraction: {target_dir}")
    print(f"Ready: {dir_name}", flush=True)
    return target_dir


def ensure_vad() -> Path:
    vad_path = MODELS_DIR / VAD_NAME
    if vad_path.is_file() and vad_path.stat().st_size > 100_000:
        print(f"Already present: {VAD_NAME}", flush=True)
        return vad_path
    download_file(VAD_URL, vad_path)
    return vad_path


def load_token_set(tokens_path: Path) -> set[str]:
    tokens = set()
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            tokens.add(parts[0])
    return tokens


def build_keywords_file(kws_dir: Path) -> Path:
    tokens_path = kws_dir / "tokens.txt"
    if not tokens_path.is_file():
        raise FileNotFoundError(f"Missing {tokens_path}")

    token_set = load_token_set(tokens_path)

    # WenetSpeech KWS uses tone-marked Chinese pinyin initial+final tokens.
    # Include Mandarin 3rd-tone sandhi (n í h ǎo) and natural tone variation on "西".
    phrase_variants = [
        ("n ǐ h ǎo l ù x ī", "NI_HAO_LUXI", 2.0, 0.20),
        ("n í h ǎo l ù x ī", "NI_HAO_LUXI", 2.0, 0.20),
        ("n ǐ h ǎo l ù x í", "NI_HAO_LUXI", 1.8, 0.22),
        ("n í h ǎo l ù x í", "NI_HAO_LUXI", 1.8, 0.22),
    ]
    lines = []
    for token_seq, label, boost, threshold in phrase_variants:
        pieces = token_seq.split()
        missing = [p for p in pieces if p not in token_set]
        if missing:
            raise ValueError(f"Tokens missing from tokens.txt for '{token_seq}': {missing}")
        line = f"{' '.join(pieces)} :{boost} #{threshold} @{label}"
        lines.append(line)
        print(f"Keyword line: {line}", flush=True)

    KEYWORDS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {KEYWORDS_FILE}", flush=True)
    return KEYWORDS_FILE


def main() -> int:
    print(
        "Checking local Sherpa-ONNX models (~270 MB total on first download; set HTTPS_PROXY if GitHub is slow)...",
        flush=True,
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    kws_dir = ensure_tarball(KWS_URL, KWS_ARCHIVE, KWS_DIR_NAME)
    ensure_vad()
    ensure_tarball(STT_URL, STT_ARCHIVE, STT_DIR_NAME)
    build_keywords_file(kws_dir)
    print("All models ready.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
