"""Batch Research, step 2: multi-file ASR/TTS benchmark with corpus WER/CER and an optional
zero-shot deepfake score for every input and TTS clip. MFA word timing lives in naturalness.py."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import stats
from speech_core import (LANGUAGES, PRIMARY_LABEL, PRIMARY_METRIC, SAMPLE_RATE, decode_audio, guess_language,
                         normalize_reference_text)
from research import (ASR_ENGINES, FEMALE_VOICE_F0_THRESHOLD_HZ, TTS_ENGINES, _settings_digest,
                      engine_support, _inference_device, release, render_result_tabs, run_research)

AUDIO_EXTENSIONS = ["wav", "mp3", "m4a", "mp4", "flac", "ogg", "aac"]
PROVENANCE = ["unknown", "human_from_scratch", "machine_draft_corrected", "published_text"]
# Pooled corpus metric per variety: (errors column, denominator column).
CORPUS_COLUMNS = {
    "hi": ("errors_norm", "reference_words_norm"),
    "hi-en": ("errors_script_tolerant", "reference_words_norm"),
    "sa": ("char_errors_norm", "reference_chars_norm"),
}


def render_project_inputs():
    """Step 1: one upload reused by the benchmark and the naturalness steps."""
    st.caption("Name each transcript like its audio (clip1.wav + clip1.txt). Up to 120 s and 50 MB per file.")
    left, right = st.columns(2)
    uploads = left.file_uploader("Recordings (test sentences)", type=AUDIO_EXTENSIONS,
                                 accept_multiple_files=True, key="batch_audio")
    reference_files = right.file_uploader("Transcripts (.txt)", type=["txt"], accept_multiple_files=True,
                                          key="batch_txt")
    st.caption("Cloning sample: a separate 2-5 minute read-aloud passage that shares no sentence with the "
               "recordings above. Only this passage is used to clone the voice.")
    left, right = st.columns(2)
    passage_audio = left.file_uploader("Cloning passage audio", type=AUDIO_EXTENSIONS, key="project_passage_audio")
    passage_text = right.file_uploader("Cloning passage text (.txt)", type=["txt"], key="project_passage_txt")
    return uploads, reference_files, passage_audio, passage_text


def render_batch_tab(uploads=None, reference_files=None):
    if uploads is None:
        uploads, reference_files = render_project_inputs()[:2]
    if not uploads:
        st.session_state.pop("batch_results", None)
        st.session_state.pop("batch_digest", None)
        st.info("Upload recordings and their .txt transcripts in step 1 first.")
        return
    try:
        ref_map = {}
        for reference_file in reference_files or []:
            key = Path(reference_file.name).stem.casefold()
            if key in ref_map:
                st.error(f"More than one reference file matches the filename stem '{Path(reference_file.name).stem}'.")
                return
            try:
                ref_map[key] = reference_file.getvalue().decode("utf-8-sig").strip()
            except UnicodeDecodeError:
                st.error(f"Reference file '{reference_file.name}' must be UTF-8 text.")
                return
        metadata_rows = []
        with st.spinner("Suggesting languages from the transcripts…"):
            for upload in uploads:
                reference = ref_map.get(Path(upload.name).stem.casefold(), "")
                language, evidence = guess_language(reference)
                metadata_rows.append({"filename": upload.name, "reference": reference, "language": language,
                                      "language evidence": evidence, "speaker": Path(upload.name).stem,
                                      "provenance": "unknown"})
        matched = sum(bool(normalize_reference_text(row["reference"])) for row in metadata_rows)
        st.caption(f"{matched} of {len(uploads)} recordings have a matching transcript. Check the language "
                   "(hi / hi-en / sa) and edit any cell if needed.")
        edited = st.data_editor(
            pd.DataFrame(metadata_rows), hide_index=True, width="stretch", num_rows="fixed", key="batch_metadata",
            disabled=["filename", "language evidence"],
            column_config={
                "language": st.column_config.SelectboxColumn("language", options=list(LANGUAGES), required=True),
                "provenance": st.column_config.SelectboxColumn("provenance", options=PROVENANCE, required=True),
            },
        )
        left, right = st.columns(2)
        asr = left.multiselect("ASR models", list(ASR_ENGINES), default=["koyal"],
                               format_func=lambda x: ASR_ENGINES[x]["label"], key="batch_asr")
        tts = right.multiselect("TTS models", list(TTS_ENGINES), default=[],
                                format_func=lambda x: TTS_ENGINES[x]["label"], key="batch_tts")
        deepfake_check = st.toggle(
            "Deepfake score", value=bool(tts), key="batch_deepfake",
            help="Zero-shot Indic synthetic-speech detector on each input recording and each TTS output. "
                 "0 = sounds human, 1 = sounds machine-made.")
        gpu_available = _inference_device(True).type == "cuda"
        with st.expander("More options"):
            columns = st.columns(2)
            judge = columns[0].selectbox(
                "Loopback judge (re-transcribes TTS output)", [None, *asr],
                format_func=lambda k: "None" if k is None else ASR_ENGINES[k]["label"], key="batch_judge")
            utmos = columns[1].toggle("UTMOS naturalness score", value=False, key="batch_utmos")
            denoise = columns[0].toggle("Adaptive denoising", value=True, key="batch_denoise")
            use_gpu = columns[1].toggle("Use GPU", value=gpu_available, disabled=not gpu_available,
                                        key="batch_use_gpu")

        settings = {"asr": asr, "tts": tts, "judge": judge, "utmos": utmos, "denoise": denoise,
                    "deepfake": deepfake_check, "use_gpu": use_gpu, "metadata": edited.to_dict("records")}
        digest = _settings_digest(b"".join(upload.getvalue() for upload in uploads), "", settings)

        if st.button("Run benchmark", type="primary", disabled=not asr, width="stretch"):
            st.session_state.pop("batch_results", None)
            results, errors = [], []
            progress = st.progress(0, text="Starting")
            for idx, upload in enumerate(uploads):
                name = upload.name
                meta = edited.iloc[idx]
                text = str(meta["reference"]).strip()
                language = str(meta["language"]).strip().lower()
                if language not in LANGUAGES:
                    errors.append({"file": name, "error": f"Unknown language '{language}' (use hi, hi-en or sa)"})
                elif not normalize_reference_text(text):
                    errors.append({"file": name, "error": "Missing reference transcript"})
                else:
                    try:
                        audio, sr, _, info = decode_audio(upload.getvalue(), Path(name).suffix, 120, return_info=True)
                        options = {"asr": asr, "tts": tts, "tts_source": "reference", "judge": judge,
                                   "sarvam_mode": "codemix", "denoise": denoise, "utmos": utmos, "release": True,
                                   "language": language, "clipping_fraction": info["clipping_fraction"],
                                   "deepfake": deepfake_check, "use_gpu": use_gpu,
                                   "defer_maya_release": "maya2-native" in tts}
                        with st.status(f"{name}: running models", expanded=False) as status:
                            result = run_research(audio, sr, text, options, status)
                        result |= {"name": name, "run_id": f"{digest[:12]}::{name}",
                                   "speaker": str(meta.get("speaker") or Path(name).stem),
                                   "provenance": str(meta.get("provenance") or "unknown")}
                        results.append(result)
                    except Exception as exc:
                        errors.append({"file": name, "error": f"{type(exc).__name__}: {exc}"})
                progress.progress((idx + 1) / len(uploads), text=f"Processed {idx + 1}/{len(uploads)}")
            maya_label = TTS_ENGINES["maya2-native"]["label"]
            if any(row.get("Step") == f"Load · {maya_label}" and row.get("Status") == "ok"
                   for result in results for row in result["log"]):
                release("maya2-native")
            st.session_state["batch_results"] = (results, errors)
            st.session_state["batch_digest"] = digest
        stored = st.session_state.get("batch_results")
        if stored is None:
            return
        if st.session_state.get("batch_digest") != digest:
            st.warning("Settings changed after the last run; the results below are from that run.")
        results, errors = stored
        if errors:
            st.warning("Some files were skipped.")
            st.dataframe(pd.DataFrame(errors), hide_index=True)
        if not results:
            return

        scores = _asr_rows(results)
        st.markdown("#### ASR results")
        _render_corpus_summary(scores)
        with st.expander("All ASR rows (file × model)"):
            st.dataframe(scores, hide_index=True, width="stretch")
            st.download_button("Download ASR CSV", scores.to_csv(index=False).encode(), "batch_asr.csv", "text/csv")

        tts_table = _tts_rows(results)
        if not tts_table.empty:
            _render_tts_summary(results, tts_table)
        deepfake_table = _deepfake_rows(results)
        if not deepfake_table.empty:
            st.markdown("#### Deepfake score")
            st.caption("Zero-shot detector, mean over 2-second speech windows. Inputs are your real recordings, so "
                       "they should score low; TTS outputs are known synthetic, so they show whether the detector "
                       "catches each engine. Research evidence, not proof.")
            st.dataframe(deepfake_table, hide_index=True, width="stretch",
                         column_config={"P(synthetic)": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                        format="%.2f")})
        st.markdown("#### One recording in detail")
        selected = st.selectbox("Inspect file", [r["name"] for r in results], key="batch_inspect")
        render_result_tabs(next(r for r in results if r["name"] == selected))
    except Exception as exc:
        st.error(f"Batch error: {type(exc).__name__}: {exc}")


def _deepfake_rows(results) -> pd.DataFrame:
    rows = []
    for result in results:
        for row in result.get("synthetic") or []:
            rows.append({"file": result["name"], "clip": row["clip"],
                         "kind": "real recording" if row["provenance"].startswith("input") else "TTS output",
                         "P(synthetic)": row.get("zero_shot_mean"),
                         "note": row.get("zero_shot_error", "")})
    return pd.DataFrame(rows)


def _asr_rows(results) -> pd.DataFrame:
    rows = []
    for result in results:
        for row in result["asr"]:
            rows.append({
                "file": result["name"], "language": result["language"], "provenance": result.get("provenance", "unknown"),
                "model_key": row["key"], "model": row["label"], "status": row["status"],
                "primary metric": PRIMARY_LABEL.get(PRIMARY_METRIC.get(result["language"], "wer")),
                "primary (%)": row.get("primary"), "WER norm (%)": row.get("wer"), "WER raw (%)": row.get("wer_raw"),
                "WER script-tol. (%)": row.get("wer_script_tolerant"), "CER norm (%)": row.get("cer"),
                "errors_norm": row.get("errors_norm"), "errors_script_tolerant": row.get("errors_script_tolerant"),
                "reference_words_norm": row.get("reference_words_norm"), "char_errors_norm": row.get("char_errors_norm"),
                "reference_chars_norm": row.get("reference_chars_norm"),
                "Latency (s)": row.get("latency"), "RTF": row.get("rtf"), "Load (s)": row.get("load_seconds"),
                "note": row.get("error") if row["status"] != "ok" else row.get("note", ""),
            })
    return pd.DataFrame(rows)


MIN_FILES_FOR_CI = 4  # resampling 2-3 files gives ranges too coarse to interpret


def _verdict(row) -> str:
    if not np.isfinite(row.get("ci_low", np.nan)) or not np.isfinite(row.get("ci_high", np.nan)):
        return "not enough files"
    if row["ci_high"] < 0:
        return f"{row['model_a']} better"
    if row["ci_low"] > 0:
        return f"{row['model_b']} better"
    return "no clear difference"


def _render_corpus_summary(scores: pd.DataFrame) -> None:
    """Pooled corpus metric per variety. Below MIN_FILES_FOR_CI files: error counts per file
    (the real data) instead of empty CI columns. From MIN_FILES_FOR_CI files: file-bootstrap 95%
    CIs and paired model tests with a plain verdict. Varieties are never pooled; unsupported
    model-language pairs are dropped before the common-file rule."""
    include_unknown = st.toggle(
        "Include files whose reference provenance is 'unknown'", value=True, key="batch_include_unknown",
        help="Turn off for thesis headline numbers once each file's provenance is set.")
    frame = scores[~scores.status.isin(["unsupported", "not configured"])].copy()
    if not include_unknown:
        frame = frame[frame.provenance != "unknown"]
    if frame.empty:
        st.info("No scored files for the summary (check the provenance filter).")
        return
    for language in [lang for lang in LANGUAGES if lang in set(frame.language)]:
        error_col, denom_col = CORPUS_COLUMNS[language]
        unit = "characters" if language == "sa" else "words"
        label = PRIMARY_LABEL[PRIMARY_METRIC[language]]
        summary, _, pairs, excluded = stats.fair_asr_comparison(
            frame, language, error_col, denom_col, model_col="model", status_col="status",
            file_col="file", language_col="language")
        st.markdown(f"**{LANGUAGES[language]} — {label}**")
        if summary.empty:
            st.info("No common set of files where every selected model produced a scored transcript.")
            _show_excluded(excluded)
            continue
        n_files = int(summary.files.min())
        common = frame[(frame.language == language) & (frame.status == "ok")
                       & frame.model.isin(summary.model)]
        common = common[common.file.isin(_common_files(common, summary.model))]
        errors = (common.groupby("model")[error_col].sum().astype(int).rename(f"wrong {unit}"))
        table = pd.DataFrame({
            "model": summary.model,
            "files": summary.files,
            f"reference {unit}": summary.reference_words,
            f"wrong {unit}": summary.model.map(errors),
            f"{label} (%)": summary.corpus_wer * 100,
        })
        if n_files >= MIN_FILES_FOR_CI:
            table["95% CI low (%)"] = summary.corpus_ci_low * 100
            table["95% CI high (%)"] = summary.corpus_ci_high * 100
            table["per-file mean (%)"] = summary.macro_wer * 100
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.2f") for c in table.columns if c.endswith("(%)")
        })
        if float(summary.largest_file_word_share.max()) > 0.5:
            st.warning("One file supplies most of the reference text; these numbers mostly describe that recording.")

        per_file = common.pivot_table(index="file", columns="model", values=error_col, aggfunc="sum")
        per_file = per_file[list(summary.model)].astype(int)
        per_file.insert(0, f"reference {unit}", common.groupby("file")[denom_col].first().astype(int))
        if n_files < MIN_FILES_FOR_CI:
            st.markdown(f"**Wrong {unit} per file**")
            st.dataframe(per_file.reset_index(), hide_index=True, width="stretch")
            st.info(f"{n_files} file(s) of {LANGUAGES[language]} so far. Confidence ranges and model-vs-model "
                    f"tests appear from {MIN_FILES_FOR_CI} files — add {MIN_FILES_FOR_CI - n_files} more. "
                    "Until then, a difference of one or two wrong words is not evidence that one model is better.")
        else:
            shown = pairs.copy()
            shown["verdict"] = shown.apply(_verdict, axis=1)
            for column in ("delta", "ci_low", "ci_high"):
                shown[column] = shown[column] * 100
            shown["p_a_better"] = shown["p_a_better"] * 100
            shown = shown.rename(columns={
                "model_a": "model A", "model_b": "model B", "delta": "A − B (points)",
                "ci_low": "95% CI low", "ci_high": "95% CI high", "p_a_better": "A better in (%) of resamples"})
            st.markdown("**Model vs model** (a difference is clear only when its whole 95% range is on one side of zero)")
            st.dataframe(shown, hide_index=True, width="stretch", column_config={
                c: st.column_config.NumberColumn(format="%.2f")
                for c in ("A − B (points)", "95% CI low", "95% CI high", "A better in (%) of resamples")
            })
            with st.expander(f"Wrong {unit} per file"):
                st.dataframe(per_file.reset_index(), hide_index=True, width="stretch")
        _show_excluded(excluded)
    st.caption("Pooled over files; 95% ranges resample whole files (2,000 draws).")


def _common_files(frame: pd.DataFrame, models) -> list:
    counts = frame.groupby("file").model.nunique()
    return list(counts[counts == len(set(models))].index)


def _show_excluded(excluded: pd.DataFrame) -> None:
    if len(excluded):
        with st.expander("Files left out of this block, with reasons"):
            st.dataframe(excluded, hide_index=True, width="stretch")


def _tts_rows(results) -> pd.DataFrame:
    rows = []
    for result in results:
        for row in result["tts"]:
            loop = row.get("loopback", {})
            raw_f0 = result.get("prosody", {}).get(row["label"], {}).get("metrics", {}).get("F0 median (Hz)")
            try:
                median_f0 = float(raw_f0)
            except (TypeError, ValueError):
                median_f0 = np.nan
            rows.append({
                "file": result["name"], "language": result["language"], "engine_key": row["key"], "engine": row["label"],
                "status": row["status"], "loopback (%)": loop.get("primary"), "loopback WER norm (%)": loop.get("wer"),
                "loopback CER (%)": loop.get("cer"), "UTMOS": row.get("utmos"), "RTF": row.get("rtf"),
                "Median F0 (Hz)": median_f0,
                "note": row.get("error") if row["status"] != "ok" else row.get("note", ""),
            })
    return pd.DataFrame(rows)


def _render_tts_summary(results, table: pd.DataFrame) -> None:
    st.markdown("#### TTS results")
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Download TTS results CSV", table.to_csv(index=False).encode(), "batch_tts.csv", "text/csv")
    ok = table[table.status == "ok"].copy()
    if ok.empty:
        return
    ok["higher-pitch candidate"] = (
        pd.to_numeric(ok["Median F0 (Hz)"], errors="coerce") >= FEMALE_VOICE_F0_THRESHOLD_HZ
    )
    for column in ("loopback (%)", "UTMOS", "RTF"):
        ok[column] = pd.to_numeric(ok[column], errors="coerce")
    summary = ok.groupby(["language", "engine"]).agg(
        files=("file", "nunique"), higher_pitch_files=("higher-pitch candidate", "sum"),
        loopback_mean=("loopback (%)", "mean"), utmos_mean=("UTMOS", "mean"), rtf_mean=("RTF", "mean"),
    ).reset_index()
    summary["ranked"] = summary.higher_pitch_files == summary.files
    st.markdown(
        "**Per-engine means** — an engine is ranked only when every successful file has measurable "
        f"median F0 at or above {FEMALE_VOICE_F0_THRESHOLD_HZ:.0f} Hz."
    )
    st.caption("F0 is a rough voice-range heuristic, not a gender test.")
    st.dataframe(summary, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.3f") for c in ("loopback_mean", "utmos_mean", "rtf_mean")
    })
    if not summary.ranked.any():
        st.info(
            "No engine has measurable median F0 above the threshold for every successful file, "
            "so no TTS ranking is claimed."
        )
    if ok["loopback (%)"].isna().all():
        st.caption("Loopback is empty: choose a loopback judge above to measure intelligibility.")
