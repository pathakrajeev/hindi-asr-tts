"""Run the ASR/TTS benchmark on a manifest from prepare_datasets.py, without the web app.

    python run_benchmark.py --manifest data/bench/manifest.csv --out results/run1 \
        --asr koyal indic-conformer-rnnt whisper-large-v3-turbo tara qwen3-asr \
        --tts indic-parler-tts --judge indic-conformer-rnnt --tts-per-language 100 --utmos

It runs exactly the same code as the app (research.run_research: preprocessing, VAD windows,
normalization and scoring), so the numbers match Batch Research. Differences:

* Model by model: each model runs on every clip, then it is released before the next one loads,
  so only one model (plus the loopback judge during TTS) is in memory at a time.
* Resumable: every finished (clip, model) result is appended to asr_rows.jsonl / tts_rows.jsonl at
  once. A rerun skips results that are already there; failed ones are retried.
* Summaries: corpus metric per variety with 95% ranges that resample whole files AND, when the
  manifest has speaker IDs, whole speakers (speaker-level is the honest range for multi-clip
  speakers), paired model tests, and a per-source breakdown.

Outputs in --out: asr_rows.csv, asr_summary.csv, asr_pairs.csv, asr_by_source.csv, tts_rows.csv,
tts_summary.csv, excluded.csv, run_config.json. Use --summarize-only to rebuild the tables.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.getLogger("streamlit").setLevel(logging.ERROR)  # no Streamlit runtime here; silence its warnings

import stats  # noqa: E402
from speech_core import LANGUAGES, PRIMARY_LABEL, PRIMARY_METRIC  # noqa: E402

CORPUS_COLUMNS = {
    "hi": ("errors_norm", "reference_words_norm"),
    "hi-en": ("errors_script_tolerant", "reference_words_norm"),
    "sa": ("char_errors_norm", "reference_chars_norm"),
}
MAX_SECONDS = 120


class _Status:
    """Stands in for st.status: run_research reports each step through .write()."""

    def __init__(self, verbose: bool):
        self.verbose = verbose

    def write(self, message):
        if self.verbose:
            print(f"    {message}", flush=True)


def _load_done(path: Path, key_cols: tuple[str, ...]) -> tuple[pd.DataFrame, set]:
    if not path.is_file():
        return pd.DataFrame(), set()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, set()
    frame = frame.drop_duplicates(subset=list(key_cols), keep="last")  # a retried result replaces the failure
    done = {tuple(r) for r in frame[frame.status.isin(["ok", "unsupported"])][list(key_cols)].itertuples(index=False)}
    return frame, done


def _append(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return str(value)


def _clean(value):
    if isinstance(value, (np.floating, float)) and not np.isfinite(value):
        return None
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _options(args, language, asr, tts, judge, clipping_fraction):
    return {"asr": asr, "tts": tts, "tts_source": "reference", "custom_tts_text": "", "judge": judge,
            "sarvam_mode": args.sarvam_mode, "denoise": not args.no_denoise, "utmos": args.utmos and bool(tts),
            "release": False, "language": language, "clipping_fraction": clipping_fraction,
            "deepfake": False, "use_gpu": not args.cpu, "maya_voice": args.maya_voice,
            "parler_speaker": None}


def _decode(row, base: Path):
    from speech_core import decode_audio

    path = Path(row["path"])
    path = path if path.is_absolute() else base / path
    audio, sr, _, info = decode_audio(path.read_bytes(), path.suffix, MAX_SECONDS, return_info=True)
    return audio, sr, info


def run_asr(args, manifest, base, out):
    import research

    path = out / "asr_rows.jsonl"
    for model in args.asr:
        # Two passes: the second retries clips that failed in the first (for example a first-load
        # error), so a transient failure does not need a manual rerun.
        for attempt in (1, 2):
            _, done = _load_done(path, ("file", "model_key"))
            todo = [r for r in manifest.to_dict("records") if (r["id"], model) not in done]
            if attempt == 2 and todo:
                print(f"  retrying {len(todo)} failed clip(s)", flush=True)
            if todo:
                _run_asr_model(args, model, todo, base, path)
        research.release(model)


def _run_asr_model(args, model, todo, base, path):
    import batch_research
    import research

    label = research.ASR_ENGINES[model]["label"]
    print(f"\n== ASR {label}: {len(todo)} clip(s) to run", flush=True)
    started = time.perf_counter()
    for index, row in enumerate(todo, 1):
        language = row["language"]
        supported, note = research.engine_support(model, language)
        if not supported:
            result_rows = [{"file": row["id"], "language": language, "model_key": model, "model": label,
                            "status": "unsupported", "note": note}]
        else:
            try:
                audio, sr, info = _decode(row, base)
                result = research.run_research(audio, sr, row["reference"],
                                               _options(args, language, [model], [], None,
                                                        info["clipping_fraction"]),
                                               _Status(args.verbose))
                result |= {"name": row["id"], "provenance": row["source"]}
                result_rows = batch_research._asr_rows([result]).to_dict("records")
            except Exception as exc:
                result_rows = [{"file": row["id"], "language": language, "model_key": model, "model": label,
                                "status": "failed", "note": f"{type(exc).__name__}: {exc}"}]
        for r in result_rows:
            r |= {"speaker": row.get("speaker", ""), "source": row["source"], "duration": row.get("duration")}
        _append(path, [{k: _clean(v) for k, v in r.items()} for r in result_rows])
        if index % 25 == 0 or index == len(todo):
            rate = (time.perf_counter() - started) / index
            print(f"  {index}/{len(todo)} · {rate:.1f} s/clip · ~{rate * (len(todo) - index) / 60:.0f} min left",
                  flush=True)


def run_tts(args, manifest, base, out):
    import batch_research
    import research

    path = out / "tts_rows.jsonl"
    _, done = _load_done(path, ("file", "engine_key"))
    # The same texts for every engine: the first N clips per language in manifest order (the
    # manifest is already a seeded, speaker-spread sample).
    texts = (manifest.groupby("language", group_keys=False).head(args.tts_per_language)
             if args.tts_per_language > 0 else manifest)
    for engine in args.tts:
        todo = [r for r in texts.to_dict("records") if (r["id"], engine) not in done]
        label = research.TTS_ENGINES[engine]["label"]
        print(f"\n== TTS {label}: {len(todo)} text(s) to run", flush=True)
        started = time.perf_counter()
        for index, row in enumerate(todo, 1):
            language = row["language"]
            supported, note = research.engine_support(engine, language)
            if not supported:
                result_rows = [{"file": row["id"], "language": language, "engine_key": engine, "engine": label,
                                "status": "unsupported", "note": note}]
            else:
                try:
                    audio, sr, info = _decode(row, base)
                    options = _options(args, language, [], [engine], args.judge, info["clipping_fraction"])
                    result = research.run_research(audio, sr, row["reference"], options, _Status(args.verbose))
                    result |= {"name": row["id"], "provenance": row["source"]}
                    result_rows = batch_research._tts_rows([result]).to_dict("records")
                    ok = next((t for t in result["tts"] if t["status"] == "ok"), None)
                    human = result["prosody"].get(research.INPUT_LABEL)
                    machine = result["prosody"].get(label)
                    if ok is not None and human and machine:
                        comparison = research.compare_prosody(human, machine, result["tts_truncated"])
                        for r in result_rows:
                            r |= {"duration ratio": comparison["Duration ratio"],
                                  "speech rate ratio": comparison["Speech rate ratio"],
                                  "pitch range ratio": comparison["Pitch range ratio"],
                                  "F0 shape correlation": comparison["F0 shape correlation"]}
                    if args.save_audio and ok is not None:
                        audio_dir = out / "tts_audio" / engine
                        audio_dir.mkdir(parents=True, exist_ok=True)
                        (audio_dir / f"{row['id']}.wav").write_bytes(ok["wav"])
                except Exception as exc:
                    result_rows = [{"file": row["id"], "language": language, "engine_key": engine, "engine": label,
                                    "status": "failed", "note": f"{type(exc).__name__}: {exc}"}]
            for r in result_rows:
                r |= {"speaker": row.get("speaker", ""), "source": row["source"],
                      "judge": args.judge or ""}
            _append(path, [{k: _clean(v) for k, v in r.items()} for r in result_rows])
            if index % 10 == 0 or index == len(todo):
                rate = (time.perf_counter() - started) / index
                print(f"  {index}/{len(todo)} · {rate:.1f} s/text · ~{rate * (len(todo) - index) / 60:.0f} min left",
                      flush=True)
        research.release(engine)
    if args.judge:
        research.release(args.judge)


# ---------------------------------------------------------------- summaries


def _speaker_level(data: pd.DataFrame, error_col: str, denom_col: str, models: list[str]):
    """Cluster bootstrap over speakers: sum errors and reference units per speaker, then resample
    speakers. Only rows with a speaker ID take part. Pairs follow the order of `models` (the
    file-level summary order), so they line up with the file-level pairs."""
    with_speaker = data[data.speaker.fillna("") != ""]
    if with_speaker.empty:
        return {}, []
    per_speaker = with_speaker.groupby(["model", "speaker"])[[error_col, denom_col]].sum().reset_index()
    out = {}
    for model, group in per_speaker.groupby("model"):
        out[model] = stats.bootstrap_ratio_ci(group[error_col], group[denom_col])
    frame = per_speaker.rename(columns={"speaker": "file"})
    models = [m for m in models if m in out]
    pairs = [stats.paired_bootstrap_delta(frame, a, b, error_col, denom_col)
             for i, a in enumerate(models) for b in models[i + 1:]]
    return out, pairs


def summarize(out: Path) -> None:
    asr, _ = _load_done(out / "asr_rows.jsonl", ("file", "model_key"))
    tts, _ = _load_done(out / "tts_rows.jsonl", ("file", "engine_key"))
    summaries, pairs_out, by_source, excluded = [], [], [], []
    if not asr.empty:
        asr.to_csv(out / "asr_rows.csv", index=False)
        scored = asr[~asr.status.isin(["unsupported", "not configured"])].copy()
        for column in ("errors_norm", "errors_script_tolerant", "reference_words_norm", "char_errors_norm",
                       "reference_chars_norm"):
            if column in scored:
                scored[column] = pd.to_numeric(scored[column], errors="coerce")
        for language in [lang for lang in LANGUAGES if lang in set(scored.language)]:
            error_col, denom_col = CORPUS_COLUMNS[language]
            metric = PRIMARY_LABEL[PRIMARY_METRIC[language]]
            summary, _, pairs, skipped = stats.fair_asr_comparison(
                scored, language, error_col, denom_col, model_col="model", status_col="status",
                file_col="file", language_col="language")
            if not skipped.empty:  # clips of the other varieties are listed too; keep only real exclusions
                skipped = skipped[~skipped.reason.str.startswith("language ")]
                if not skipped.empty:
                    excluded.append(skipped.assign(language=language))
            if summary.empty:
                continue
            common_files = set(scored[(scored.language == language) & (scored.status == "ok")]
                               .groupby("file").model.nunique().loc[lambda s: s == len(summary)].index)
            data = scored[(scored.language == language) & (scored.status == "ok")
                          & scored.file.isin(common_files) & scored.model.isin(summary.model)]
            speaker_ci, speaker_pairs = _speaker_level(data, error_col, denom_col, list(summary.model))
            speakers = data[data.speaker.fillna("") != ""].speaker.nunique()
            for record in summary.to_dict("records"):
                sp = speaker_ci.get(record["model"], {})
                summaries.append({
                    "language": language, "metric": metric, "model": record["model"], "files": record["files"],
                    "speakers": speakers, "reference units": record["reference_words"],
                    "corpus (%)": record["corpus_wer"] * 100,
                    "file CI low (%)": record["corpus_ci_low"] * 100, "file CI high (%)": record["corpus_ci_high"] * 100,
                    "speaker CI low (%)": sp.get("ci_low", np.nan) * 100,
                    "speaker CI high (%)": sp.get("ci_high", np.nan) * 100,
                    "per-file mean (%)": record["macro_wer"] * 100,
                })
            speaker_lookup = {(p["model_a"], p["model_b"]): p for p in speaker_pairs}
            for p in pairs.to_dict("records"):
                sp = speaker_lookup.get((p["model_a"], p["model_b"]), {})
                pairs_out.append({
                    "language": language, "model A": p["model_a"], "model B": p["model_b"], "files": p["files"],
                    "A - B (points)": p["delta"] * 100,
                    "file CI low": p["ci_low"] * 100, "file CI high": p["ci_high"] * 100,
                    "speaker CI low": sp.get("ci_low", np.nan) * 100, "speaker CI high": sp.get("ci_high", np.nan) * 100,
                    "verdict": _verdict(p["ci_low"], p["ci_high"], sp, p["model_a"], p["model_b"]),
                })
            for (source, model), group in data.groupby(["source", "model"]):
                ci = stats.bootstrap_ratio_ci(group[error_col], group[denom_col])
                by_source.append({"language": language, "source": source, "model": model, "files": ci["files"],
                                  "corpus (%)": ci["value"] * 100, "file CI low (%)": ci["ci_low"] * 100,
                                  "file CI high (%)": ci["ci_high"] * 100})
    pd.DataFrame(summaries).to_csv(out / "asr_summary.csv", index=False)
    pd.DataFrame(pairs_out).to_csv(out / "asr_pairs.csv", index=False)
    pd.DataFrame(by_source).to_csv(out / "asr_by_source.csv", index=False)
    (pd.concat(excluded) if excluded else pd.DataFrame(columns=["file", "reason", "language"])).to_csv(
        out / "excluded.csv", index=False)
    if not tts.empty:
        tts.to_csv(out / "tts_rows.csv", index=False)
        ok = tts[tts.status == "ok"].copy()
        rows = []
        for (language, engine), group in ok.groupby(["language", "engine"]):
            row = {"language": language, "engine": engine, "texts": group.file.nunique()}
            for column in ("loopback (%)", "UTMOS", "RTF", "duration ratio", "speech rate ratio", "pitch range ratio"):
                if column in group:
                    ci = stats.bootstrap_mean_ci(pd.to_numeric(group[column], errors="coerce"))
                    row |= {f"{column} mean": ci["mean"], f"{column} CI low": ci["ci_low"],
                            f"{column} CI high": ci["ci_high"]}
            rows.append(row)
        pd.DataFrame(rows).to_csv(out / "tts_summary.csv", index=False)
    _print_summary(out)


def _verdict(low, high, speaker, a, b) -> str:
    # The speaker-level range is wider and the honest one when available; use it for the verdict.
    lo, hi = speaker.get("ci_low", np.nan), speaker.get("ci_high", np.nan)
    if np.isfinite(lo) and np.isfinite(hi):
        low, high, basis = lo * 100, hi * 100, "speakers"
    else:
        low, high, basis = low * 100, high * 100, "files"
    if not (np.isfinite(low) and np.isfinite(high)):
        return "not enough data"
    if high < 0:
        return f"{a} better ({basis})"
    if low > 0:
        return f"{b} better ({basis})"
    return f"no clear difference ({basis})"


def _read_table(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):  # nothing scored yet: the CSV has no columns
        return pd.DataFrame()


def _print_summary(out: Path) -> None:
    table = _read_table(out / "asr_summary.csv")
    if not table.empty:
        print("\nASR summary (corpus metric, 95% ranges)")
        print(table.round(2).to_string(index=False))
    table = _read_table(out / "tts_summary.csv")
    if not table.empty:
        columns = [c for c in table.columns if not c.endswith(("CI low", "CI high"))]
        print("\nTTS summary (means)")
        print(table[columns].round(3).to_string(index=False))
    failed = _read_table(out / "asr_rows.csv")
    if not failed.empty and "status" in failed:
        failed = failed[failed.status == "failed"]
        if not failed.empty:
            print(f"\n{len(failed)} ASR result(s) failed; first errors (rerun retries them):")
            for model, group in failed.groupby("model"):
                note = str(group["note"].iloc[0])[:160] if "note" in group else "(no error message)"
                print(f"  {model}: {len(group)} × {note}")
    print(f"\nTables written to {out}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--asr", nargs="*", default=[], help="ASR model keys (see research.ASR_ENGINES)")
    parser.add_argument("--tts", nargs="*", default=[], help="TTS engine keys (see research.TTS_ENGINES)")
    parser.add_argument("--judge", help="ASR model that re-transcribes TTS output (loopback)")
    parser.add_argument("--languages", nargs="*", help="only these varieties (hi hi-en sa)")
    parser.add_argument("--sources", nargs="*", help="only these manifest sources")
    parser.add_argument("--limit", type=int, default=0, help="first N clips per language (0 = all)")
    parser.add_argument("--tts-per-language", type=int, default=100, help="texts per language for TTS (0 = all)")
    parser.add_argument("--utmos", action="store_true", help="score TTS output with UTMOS")
    parser.add_argument("--save-audio", action="store_true", help="keep the TTS wav files (for listening tests)")
    parser.add_argument("--sarvam-mode", default="codemix", choices=["codemix", "transcribe"])
    parser.add_argument("--maya-voice", default="Ahana")
    parser.add_argument("--no-denoise", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="run local models on the CPU")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--verbose", action="store_true", help="print every pipeline step")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(out)
        return 0

    import research

    unknown = [k for k in args.asr if k not in research.ASR_ENGINES] + \
              [k for k in args.tts if k not in research.TTS_ENGINES] + \
              ([args.judge] if args.judge and args.judge not in research.ASR_ENGINES else [])
    if unknown:
        parser.error(f"unknown model key(s): {', '.join(unknown)}. ASR: {', '.join(research.ASR_ENGINES)}; "
                     f"TTS: {', '.join(research.TTS_ENGINES)}")
    manifest_path = Path(args.manifest)
    manifest = pd.read_csv(manifest_path, dtype=str).fillna("")
    if args.languages:
        manifest = manifest[manifest.language.isin(args.languages)]
    if args.sources:
        manifest = manifest[manifest.source.isin(args.sources)]
    if args.limit > 0:
        manifest = manifest.groupby("language", group_keys=False).head(args.limit)
    if manifest.empty:
        parser.error("no clips left after filtering")
    config = vars(args) | {"clips": len(manifest), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                           "manifest_counts": manifest.groupby(["source", "language"]).size()
                           .rename("clips").reset_index().to_dict("records")}
    (out / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(manifest)} clip(s): " + ", ".join(f"{k} {v}" for k, v in manifest.language.value_counts().items()))
    base = manifest_path.resolve().parent
    if args.asr:
        run_asr(args, manifest, base, out)
    if args.tts:
        run_tts(args, manifest, base, out)
    summarize(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
