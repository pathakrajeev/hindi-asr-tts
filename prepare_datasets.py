"""Export public Hindi, Hindi-English and Sanskrit test sets into one benchmark manifest.

    python prepare_datasets.py --out data/bench --sources fleurs-hi lahaja kathbath-hi kathbath-sa mucs \
        --per-source 500

Writes <out>/audio/<source>/<id>.wav (16 kHz mono PCM16) and <out>/manifest.csv with one row per clip:
    id, path, reference, language, speaker, source, split, duration
run_benchmark.py reads that manifest. Re-running is safe: clips already exported are kept.

Sources (gated ones need HF_TOKEN and accepted terms on Hugging Face):
    fleurs-hi     google/fleurs hi_in, test split (418 clips; no speaker IDs in the release)
    lahaja        ai4bharat/Lahaja, test split (6,152 clips, accent benchmark; gated)
    kathbath-hi   ai4bharat/Kathbath hindi, VALID split (the Hugging Face copy has no test split; gated)
    kathbath-sa   ai4bharat/Kathbath sanskrit, VALID split (gated)
    mucs          MUCS 2021 Hindi-English test set, OpenSLR 104 (444 MB download)
    local:<csv>   your own data, e.g. Vaksancayah, the official Kathbath test sets or your recordings.
                  CSV columns: path, reference, language (hi | hi-en | sa); optional: speaker, id, split.

Sampling: --per-source N picks N clips spread across speakers (round-robin over speakers in a seeded
random order), so a sample is reproducible and not dominated by a few speakers. 0 = take all.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import random
import re
import sys
import tarfile
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SAMPLE_RATE = 16_000
MAX_SECONDS = 120.0  # same limit as Batch Research
MANIFEST_COLUMNS = ["id", "path", "reference", "language", "speaker", "source", "split", "duration"]

HF_SOURCES = {
    # name: (repo, revision, files prefix, language, split label, text column, speaker column)
    "fleurs-hi": ("google/fleurs", "refs/convert/parquet", "hi_in/test/", "hi", "test", "raw_transcription", None),
    "lahaja": ("ai4bharat/Lahaja", None, "data/test-", "hi", "test", "text", "sp_id"),
    "kathbath-hi": ("ai4bharat/Kathbath", None, "hindi/valid-", "hi", "valid", "text", "speaker_id"),
    "kathbath-sa": ("ai4bharat/Kathbath", None, "sanskrit/valid-", "sa", "valid", "text", "speaker_id"),
}
MUCS_URLS = [f"https://{host}/resources/104/Hindi-English_test.tar.gz"
             for host in ("openslr.trmal.net", "openslr.elda.org", "openslr.magicdatatech.com")]


def _token() -> str | None:
    token = os.getenv("HF_TOKEN")
    if not token and Path(".env").is_file():
        try:
            from dotenv import dotenv_values
            token = dotenv_values(".env").get("HF_TOKEN")
        except ImportError:
            pass
    return token or None


def _safe_id(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value)).strip("._")[:120] or "clip"


def sample_by_speaker(items: list[dict], n: int, seed: int) -> list[dict]:
    """Round-robin over speakers in a seeded random order. Items without a speaker each count as
    their own group. n <= 0 keeps everything (in a seeded order)."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for index, item in enumerate(items):
        groups[item.get("speaker") or f"__item{index}"].append(item)
    keys = sorted(groups)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(groups[key])
    picked, round_index = [], 0
    limit = n if n > 0 else len(items)
    while len(picked) < limit:
        progressed = False
        for key in keys:
            if round_index < len(groups[key]):
                picked.append(groups[key][round_index])
                progressed = True
                if len(picked) == limit:
                    break
        if not progressed:
            break
        round_index += 1
    return picked


def _to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    audio = np.asarray(audio, np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)


def _decode(raw: bytes, name_hint: str = "") -> np.ndarray:
    try:
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except Exception:  # formats soundfile cannot read (m4a, mp3): decode through librosa/ffmpeg
        import librosa

        suffix = Path(name_hint).suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(raw)
            temp = handle.name
        try:
            audio, sr = librosa.load(temp, sr=None, mono=True)
        finally:
            Path(temp).unlink(missing_ok=True)
    return _to_16k(audio, int(sr))


def _write_clip(out_dir: Path, source: str, clip_id: str, audio: np.ndarray) -> Path:
    path = out_dir / "audio" / source / f"{clip_id}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 1.0:
        audio = audio / peak
    sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
    return path


def _row(out_dir: Path, path: Path, clip_id: str, reference: str, language: str, speaker, source: str,
         split: str, duration: float) -> dict:
    return {"id": clip_id, "path": path.relative_to(out_dir).as_posix(), "reference": " ".join(str(reference).split()),
            "language": language, "speaker": "" if speaker is None else f"{source}:{speaker}",
            "source": source, "split": split, "duration": round(duration, 3)}


# ---------------------------------------------------------------- Hugging Face parquet sources


def export_hf(name: str, out_dir: Path, per_source: int, seed: int, existing: set[str], log=print) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    repo, revision, prefix, language, split, text_col, speaker_col = HF_SOURCES[name]
    token = _token()
    api = HfApi(token=token)
    folder = prefix.split("/")[0]
    files = sorted(f.path for f in api.list_repo_tree(repo, repo_type="dataset", revision=revision,
                                                      path_in_repo=folder, recursive=True)
                   if f.path.startswith(prefix) and f.path.endswith(".parquet"))
    if not files:
        raise RuntimeError(f"No parquet files under {repo}/{prefix}. Check access (HF_TOKEN, accepted terms).")
    audio_col = None
    # Pass 1: metadata only (no audio), to sample by speaker before decoding any audio.
    items = []
    local_files = []
    for file in files:
        log(f"{name}: downloading {file}")
        local = hf_hub_download(repo, file, repo_type="dataset", revision=revision, token=token)
        local_files.append(local)
        schema = pq.read_schema(local)
        audio_col = audio_col or next(c for c in ("audio", "audio_filepath") if c in schema.names)
        columns = [text_col] + ([speaker_col] if speaker_col else [])
        table = pq.read_table(local, columns=columns).to_pandas()
        for row_index, row in enumerate(table.itertuples(index=False)):
            data = row._asdict()
            items.append({"file": local, "row": row_index, "reference": data[text_col],
                          "speaker": str(data[speaker_col]) if speaker_col else None})
    picked = sample_by_speaker(items, per_source, seed)
    log(f"{name}: {len(items)} clips available, {len(picked)} selected")
    by_file: dict[str, list[dict]] = defaultdict(list)
    for item in picked:
        by_file[item["file"]].append(item)
    rows = []
    for local, chosen in by_file.items():
        parquet = pq.ParquetFile(local)
        wanted = {item["row"]: item for item in chosen}
        offset = 0
        for group in range(parquet.num_row_groups):
            size = parquet.metadata.row_group(group).num_rows
            hits = [r for r in wanted if offset <= r < offset + size]
            if hits:
                audio_values = parquet.read_row_group(group, columns=[audio_col]).column(audio_col).to_pylist()
                for r in hits:
                    item = wanted[r]
                    stem = Path(str((audio_values[r - offset] or {}).get("path") or f"row{r}")).stem
                    clip_id = _safe_id(f"{name}_{Path(local).stem[-12:]}_{r}_{stem}")
                    if clip_id in existing:
                        continue
                    value = audio_values[r - offset] or {}
                    if not value.get("bytes"):
                        log(f"{name}: row {r} has no embedded audio; skipped")
                        continue
                    try:
                        audio = _decode(value["bytes"], value.get("path") or "")
                    except Exception as exc:
                        log(f"{name}: row {r} could not be decoded ({exc}); skipped")
                        continue
                    duration = len(audio) / SAMPLE_RATE
                    if not 0.2 <= duration <= MAX_SECONDS or not str(item["reference"]).strip():
                        continue
                    path = _write_clip(out_dir, name, clip_id, audio)
                    rows.append(_row(out_dir, path, clip_id, item["reference"], language, item["speaker"],
                                     name, split, duration))
            offset += size
    return rows


# ---------------------------------------------------------------- MUCS 2021 (Kaldi layout)


def _download(urls: list[str], target: Path, log=print) -> Path:
    if target.is_file() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for url in urls:
        try:
            log(f"downloading {url}")
            partial = target.with_suffix(target.suffix + ".part")
            request = urllib.request.Request(url, headers={"User-Agent": "dataset-export"})
            with urllib.request.urlopen(request, timeout=120) as response, open(partial, "wb") as handle:
                while chunk := response.read(1 << 20):
                    handle.write(chunk)
            partial.replace(target)
            return target
        except OSError as exc:
            last = exc
            log(f"  failed: {exc}")
    raise RuntimeError(f"Could not download from any mirror: {last}")


def _kaldi_table(path: Path) -> dict[str, str]:
    table = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            table[parts[0]] = parts[1].strip()
    return table


def export_mucs(out_dir: Path, per_source: int, seed: int, existing: set[str], log=print,
                local_dir: str | None = None) -> list[dict]:
    import librosa

    if local_dir:
        root = Path(local_dir)
    else:
        archive = _download(MUCS_URLS, out_dir / "downloads" / "Hindi-English_test.tar.gz", log)
        root = out_dir / "downloads" / "mucs_hi_en_test"
        if not root.is_dir():
            log("extracting MUCS archive")
            with tarfile.open(archive) as tar:
                tar.extractall(root, filter="data")
    texts = list(root.rglob("text"))
    if not texts:
        raise RuntimeError(f"No Kaldi 'text' file under {root}.")
    kaldi = texts[0].parent
    text = _kaldi_table(kaldi / "text")
    segments = {}
    if (kaldi / "segments").is_file():
        for utt, rest in _kaldi_table(kaldi / "segments").items():
            rec, start, end = rest.split()[:3]
            segments[utt] = (rec, float(start), float(end))
    wav_scp = _kaldi_table(kaldi / "wav.scp") if (kaldi / "wav.scp").is_file() else {}
    audio_files = {p.name: p for p in root.rglob("*") if p.suffix.lower() in {".wav", ".flac", ".mp3"}}

    def recording_path(rec: str) -> Path | None:
        entry = wav_scp.get(rec, rec + ".wav")
        candidates = [t for t in entry.split() if re.search(r"\.(wav|flac|mp3)$", t, re.I)] or [entry]
        name = Path(candidates[-1]).name
        return audio_files.get(name) or audio_files.get(rec + ".wav")

    items = []
    for utt, transcript in text.items():
        rec = segments[utt][0] if utt in segments else utt
        # No speaker IDs are released; one recording is one lecture, so it is the resampling cluster.
        items.append({"utt": utt, "reference": transcript, "speaker": f"rec:{rec}"})
    picked = sample_by_speaker(items, per_source, seed)
    log(f"mucs: {len(items)} utterances available, {len(picked)} selected")
    by_rec: dict[str, list[dict]] = defaultdict(list)
    for item in picked:
        rec = segments[item["utt"]][0] if item["utt"] in segments else item["utt"]
        by_rec[rec].append(item)
    rows = []
    for rec, chosen in by_rec.items():
        path = recording_path(rec)
        if path is None:
            log(f"mucs: audio for recording {rec} not found; {len(chosen)} utterance(s) skipped")
            continue
        audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        for item in chosen:
            clip_id = _safe_id(f"mucs_{item['utt']}")
            if clip_id in existing:
                continue
            if item["utt"] in segments:
                _, start, end = segments[item["utt"]]
                clip = audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
            else:
                clip = audio
            duration = len(clip) / SAMPLE_RATE
            if not 0.2 <= duration <= MAX_SECONDS:
                continue
            out = _write_clip(out_dir, "mucs", clip_id, clip)
            rows.append(_row(out_dir, out, clip_id, item["reference"], "hi-en", item["speaker"], "mucs", "test", duration))
    return rows


# ---------------------------------------------------------------- local CSV


def export_local(csv_path: str, out_dir: Path, per_source: int, seed: int, existing: set[str], log=print) -> list[dict]:
    import librosa

    table = pd.read_csv(csv_path, dtype=str).fillna("")
    missing = {"path", "reference", "language"} - set(table.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing column(s): {', '.join(sorted(missing))}")
    base = Path(csv_path).resolve().parent
    source = _safe_id(Path(csv_path).stem)
    items = [{**row, "speaker": row.get("speaker") or None} for row in table.to_dict("records")]
    picked = sample_by_speaker(items, per_source, seed)
    log(f"{source}: {len(items)} clips listed, {len(picked)} selected")
    rows = []
    for item in picked:
        language = item["language"].strip().lower()
        if language not in {"hi", "hi-en", "sa"}:
            log(f"{source}: unknown language {language!r} for {item['path']}; skipped")
            continue
        audio_path = Path(item["path"])
        audio_path = audio_path if audio_path.is_absolute() else base / audio_path
        clip_id = _safe_id(f"{source}_{item.get('id') or audio_path.stem}")
        if clip_id in existing:
            continue
        try:
            audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        except Exception as exc:
            log(f"{source}: {audio_path} could not be read ({exc}); skipped")
            continue
        duration = len(audio) / SAMPLE_RATE
        if not 0.2 <= duration <= MAX_SECONDS or not item["reference"].strip():
            continue
        out = _write_clip(out_dir, source, clip_id, audio)
        rows.append(_row(out_dir, out, clip_id, item["reference"], language, item["speaker"], source,
                         item.get("split") or "test", duration))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/bench", help="output folder (default data/bench)")
    parser.add_argument("--sources", nargs="+", required=True,
                        help="fleurs-hi lahaja kathbath-hi kathbath-sa mucs local:<csv>")
    parser.add_argument("--per-source", type=int, default=500, help="clips per source, spread over speakers; 0 = all")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--mucs-dir", help="already extracted MUCS Hindi-English test folder (skips the download)")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    manifest = pd.read_csv(manifest_path, dtype=str).fillna("") if manifest_path.is_file() else \
        pd.DataFrame(columns=MANIFEST_COLUMNS)
    existing = set(manifest["id"])
    new_rows = []
    for source in args.sources:
        try:
            if source in HF_SOURCES:
                rows = export_hf(source, out_dir, args.per_source, args.seed, existing)
            elif source == "mucs":
                rows = export_mucs(out_dir, args.per_source, args.seed, existing, local_dir=args.mucs_dir)
            elif source.startswith("local:"):
                rows = export_local(source[len("local:"):], out_dir, args.per_source, args.seed, existing)
            else:
                print(f"unknown source {source!r}", file=sys.stderr)
                continue
        except Exception as exc:
            print(f"{source}: FAILED ({type(exc).__name__}: {exc})", file=sys.stderr)
            continue
        existing |= {row["id"] for row in rows}
        new_rows += rows
        print(f"{source}: exported {len(rows)} new clip(s)")
    if new_rows:
        manifest = pd.concat([manifest, pd.DataFrame(new_rows)], ignore_index=True)
    manifest = manifest[MANIFEST_COLUMNS]
    manifest.to_csv(manifest_path, index=False, quoting=csv.QUOTE_MINIMAL)
    summary = manifest.groupby(["source", "language"]).agg(
        clips=("id", "count"), speakers=("speaker", lambda s: s[s != ""].nunique())).reset_index()
    print(f"\n{manifest_path}: {len(manifest)} clips")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
