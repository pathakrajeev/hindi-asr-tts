"""Batch Research steps 3-5: MFA word durations, fine-tuning and cloning, held-out evaluation.

Every button calls naturalness.py (the same code as naturalness_cli.py, which keeps the advanced steps).
"""
from __future__ import annotations

import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import naturalness as nat

BASELINE = "mms-tts-hin"
FINE_TUNED = "mms-tts-hin-ft"
REPORT_COLUMNS = {
    "system": "system", "sentences": "test sentences", "word_mae_ms": "word timing error (ms)",
    "mean_diff_ms (human-machine)": "human − machine (ms)", "rhythm_corr": "rhythm match (0-1)",
    "pause_f1": "pause placement (0-1)", "speaker_sim": "speaker similarity", "utmos": "UTMOS (1-5)",
    "synthetic_prob": "deepfake score (0-1)",
}


def _run(label: str, fn):
    """Run one pipeline step with its log lines streamed into a status box."""
    with st.status(label, expanded=True) as status:
        try:
            result = fn(lambda message: status.write(str(message)))
            failures = result.get("failed", []) if isinstance(result, dict) else []
            if failures:
                status.update(label=f"{label}: partial", state="error")
                st.warning(f"{len(failures)} file(s) failed. See the filenames below.")
                st.code("\n".join(str(path) for path in failures), language="text")
            else:
                status.update(label=f"{label}: done", state="complete")
            return result
        except Exception as exc:
            status.update(label=f"{label}: failed", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            return None


def _systems_with_pairs(corpus: nat.Corpus, split: str | None = None) -> set[str]:
    if not corpus.pairs_csv.is_file():
        return set()
    try:
        pairs = nat.load_pairs(corpus)
    except Exception:
        return set()
    if pairs.empty:
        return set()
    if split:
        pairs = pairs[pairs.split == split]
    return set(pairs.system)


def _shared_recordings(shared) -> tuple[list[tuple[str, bytes, str]], tuple[str, bytes, str] | None, list[str]]:
    """Pair the project-level audio uploads with same-stem transcripts."""
    if not shared:
        return [], None, []
    uploads, references, passage_audio, passage_text = shared
    texts = {}
    for ref in references or []:
        try:
            texts[Path(ref.name).stem.casefold()] = ref.getvalue().decode("utf-8-sig").strip()
        except UnicodeDecodeError:
            texts[Path(ref.name).stem.casefold()] = ""
    recordings, unmatched = [], []
    for upload in uploads or []:
        text = texts.get(Path(upload.name).stem.casefold(), "")
        if text:
            recordings.append((upload.name, upload.getvalue(), text))
        else:
            unmatched.append(upload.name)
    passage = None
    if passage_audio is not None and passage_text is not None:
        passage = (passage_audio.name, passage_audio.getvalue(), passage_text.getvalue().decode("utf-8-sig").strip())
    return recordings, passage, unmatched


def _render_inspector(corpus: nat.Corpus) -> None:
    """Waveform + spectrogram with MFA word boundaries, to judge alignment quality by eye and ear."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    st.markdown("#### Alignment inspector")
    st.caption("Check that each boundary sits where the word starts and ends. A word with under "
               f"{nat.COLLAPSE_MS_PER_PHONE:.0f} ms per akshara is almost certainly squeezed by the aligner.")
    texts = corpus.text_of()
    left, mid, right = st.columns(3)
    source = left.selectbox("Source", [nat.HUMAN, *corpus.systems()], key="nat_insp_source")
    speaker = mid.selectbox("Speaker", corpus.speakers(), key="nat_insp_speaker")
    sid = right.selectbox("Sentence", list(texts), key="nat_insp_sid")
    audio_path, grid = corpus.audio(source, speaker, sid), corpus.textgrid(source, speaker, sid)
    if audio_path is None or not grid.is_file():
        st.info("No audio or alignment for this choice yet.")
        return
    st.caption(texts[sid])
    y, sr = nat._load_mono(audio_path, nat.MFA_SR)
    words = nat.word_intervals(grid, len(y) / sr)
    st.audio(y, sample_rate=sr)
    fig, (ax_w, ax_s) = plt.subplots(2, 1, figsize=(12, 4.5), sharex=True, constrained_layout=True)
    t = np.arange(len(y)) / sr
    ax_w.plot(t, y, linewidth=0.5, color="#2a78d6")
    ax_s.specgram(y, NFFT=400, Fs=sr, noverlap=240, cmap="magma")
    ax_s.set_ylim(0, 6000)
    for i, w in enumerate(words):
        bad = w["dur_s"] * 1000 / max(w["n_phones"], 1) < nat.COLLAPSE_MS_PER_PHONE
        for ax in (ax_w, ax_s):
            ax.axvline(w["start_s"], color="#1baf7a", linewidth=1)
            ax.axvline(w["end_s"], color="#e34948" if bad else "#eda100", linewidth=1, linestyle="--")
        ax_w.text((w["start_s"] + w["end_s"]) / 2, ax_w.get_ylim()[1] * 0.85, str(i),
                  ha="center", fontsize=9, color="#e34948" if bad else "black")
    ax_w.set(ylabel="amplitude", title="Numbers = word index (see table); red = squeezed word")
    ax_s.set(xlabel="time (s)", ylabel="Hz")
    st.pyplot(fig, alt="Waveform and spectrogram with MFA word boundaries")
    plt.close(fig)
    table = pd.DataFrame(words)[["word_idx", "word", "start_s", "end_s", "dur_s", "n_phones", "pause_after_s"]]
    table["ms_per_akshara"] = (table.dur_s * 1000 / table.n_phones.clip(lower=1)).round(0)
    table["squeezed"] = table.ms_per_akshara < nat.COLLAPSE_MS_PER_PHONE
    st.dataframe(table, hide_index=True, alt="Word intervals for the inspected sentence")
    lexicon = corpus.root / "alignments" / "_lexicon_used.dict"
    if lexicon.is_file():
        st.download_button("Download the MFA lexicon used", lexicon.read_bytes(), lexicon.name, "text/plain",
                           key="nat_dl_lexicon", icon=":material/download:")


def _render_listening(corpus: nat.Corpus) -> None:
    trials_path = corpus.root / "listening" / "trials.csv"
    if not trials_path.is_file():
        st.info("Click 'Build listening test' above first.", title="No listening test yet")
        return
    try:
        trials = pd.read_csv(trials_path, dtype=str)
    except pd.errors.EmptyDataError:
        trials = pd.DataFrame()
    if trials.empty:
        st.info("The listening test has no trials: it needs test sentences with both human and machine audio.")
        return
    listener = st.session_state.get("nat_listener")
    if not listener:
        with st.form("nat_listener_form"):
            st.markdown("Each trial plays two recordings of the same sentence. **One is a real person, one is "
                        "computer-generated.** Listen to both, then choose the real person. Use headphones in a "
                        "quiet room.")
            name = st.text_input("Listener ID", placeholder="e.g. L07")
            consent = st.checkbox("I agree that my anonymous answers are stored for this research study.")
            if st.form_submit_button("Start", type="primary") and name.strip() and consent:
                st.session_state.nat_listener = name.strip()
                st.rerun()
        return

    mine = nat.listener_trials(trials, listener)
    responses = corpus.root / "listening" / "responses.csv"
    done = set()
    if responses.is_file():
        previous = pd.read_csv(responses, dtype=str)
        done = set(previous[previous.listener == listener].trial_id)
    remaining = mine[~mine.trial_id.isin(done)]
    finished = len(mine) - len(remaining)
    st.progress(finished / max(len(mine), 1), text=f"Listener {listener}: {finished} of {len(mine)} done")
    if remaining.empty:
        st.success("All trials done. Thank you!", title="Finished")
        if st.button("Next listener", icon=":material/person_add:"):
            st.session_state.pop("nat_listener", None)
            st.rerun()
        return
    trial = remaining.iloc[0]
    if st.session_state.get("nat_trial") != trial.trial_id:
        st.session_state.nat_trial, st.session_state.nat_trial_t0 = trial.trial_id, time.time()
    clips = corpus.root / "listening" / "clips"
    with st.form(f"nat_trial_{trial.trial_id}"):
        left, right = st.columns(2)
        with left:
            st.markdown("**Recording A**")
            st.audio(str(clips / trial.clip_a), alt="Recording A")
        with right:
            st.markdown("**Recording B**")
            st.audio(str(clips / trial.clip_b), alt="Recording B")
        answer = st.segmented_control("Which recording is the real person?", ["A", "B"], key=f"ans_{trial.trial_id}")
        if st.form_submit_button("Submit and continue", type="primary"):
            if answer is None:
                st.warning("Choose A or B first.")
            else:
                nat.record_response(corpus, {
                    "time": pd.Timestamp.now().isoformat(timespec="seconds"), "listener": listener,
                    "trial_id": trial.trial_id, "system": trial.system, "sentence_id": trial.sentence_id,
                    "speaker": trial.speaker, "answer": answer, "human_is": trial.human_is,
                    "correct": answer == trial.human_is,
                    "response_s": round(time.time() - st.session_state.nat_trial_t0, 1)})
                st.rerun()


def _render_listening_results(corpus: nat.Corpus) -> None:
    report, per_listener = nat.listening_report(corpus)
    if report.empty:
        st.info("No listening-test responses yet.", title="Nothing to analyse")
        return
    st.caption("Share of trials where listeners picked the real human. 50% means they could not tell human "
               "from machine (the goal); the bar shows the Wilson 95% interval.")
    base = alt.Chart(report).encode(y=alt.Y("system:N", title=None))
    chart = (base.mark_rule().encode(x=alt.X("ci_low:Q", title="Human correctly identified",
                                             scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")), x2="ci_high:Q")
             + base.mark_point(filled=True, size=80).encode(x="human_identified:Q", tooltip=list(report.columns))
             + alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="x:Q"))
    st.altair_chart(chart, alt="Human-identification rate per system with 95% intervals; dashed line marks chance")
    st.dataframe(report, hide_index=True, alt="Listening-test results per system")
    with st.expander("Per listener"):
        st.dataframe(per_listener, hide_index=True, alt="Accuracy per listener and system")
    responses = corpus.root / "listening" / "responses.csv"
    st.download_button("Download responses CSV", responses.read_bytes(), "responses.csv", "text/csv",
                       icon=":material/download:")
    st.caption("Hugging Face Spaces storage is not persistent: download responses after each session.")


def _align_and_rebuild(corpus: nat.Corpus, systems: list[str], log) -> dict:
    """MFA on the human recordings and the given systems, then word durations and human − machine diffs."""
    result = nat.align_corpus(corpus, [nat.HUMAN, *systems], log=log)
    durations = nat.build_durations(corpus)
    pairs = nat.build_pairs(corpus, durations)
    log(f"{len(durations)} aligned words; {len(pairs)} human/machine word pairs")
    if result.get("oov_words"):
        log("Out-of-vocabulary words (their sentences are skipped): " + ", ".join(result["oov_words"][:30]))
    return result


NEEDS = {  # minimums enforced by mms_finetune.py and naturalness.train_duration_model
    "finetune": {"train": 5, "dev": 2, "train_words": 0},
    "correct": {"train": 5, "dev": 1, "train_words": 20},
}


def _usable(corpus: nat.Corpus, system: str) -> dict:
    """Sentences and words per split that have valid human/machine pairs for `system`."""
    pairs = nat.load_pairs(corpus, system) if corpus.pairs_csv.is_file() else pd.DataFrame()
    out = {}
    for split in nat.SPLITS:
        part = pairs[pairs.split == split] if not pairs.empty else pairs
        out[split] = part[["speaker", "sentence_id"]].drop_duplicates().shape[0] if not part.empty else 0
    out["train_words"] = int((pairs.split == "train").sum()) if not pairs.empty else 0
    return out


def _shortfall(corpus: nat.Corpus, system: str, method: str) -> str:
    """Empty when `system` has enough usable data for `method`, else a plain explanation."""
    have, need = _usable(corpus, system), NEEDS[method]
    missing = [f"{need[k]} {k} sentences (have {have[k]})" for k in ("train", "dev") if have[k] < need[k]]
    if have["train_words"] < need["train_words"]:
        missing.append(f"{need['train_words']} train words (have {have['train_words']})")
    return ("Needs " + ", ".join(missing) + ". Start a new corpus with more sentences (step 3).") if missing else ""


def _dropped(corpus: nat.Corpus, system: str) -> pd.DataFrame:
    """Recorded sentences that give no valid pairs for `system`, with the reason."""
    if not corpus.durations_csv.is_file():
        return pd.DataFrame()
    durations = pd.read_csv(corpus.durations_csv, keep_default_na=False, dtype={"speaker": str, "sentence_id": str})
    usable = set()
    if corpus.pairs_csv.is_file():
        pairs = nat.load_pairs(corpus, system)
        usable = set(zip(pairs.speaker, pairs.sentence_id)) if not pairs.empty else set()
    splits, texts, rows = corpus.splits(), corpus.text_of(), []
    for speaker in corpus.speakers():
        for sid, text in texts.items():
            if (speaker, sid) in usable or corpus.audio(nat.HUMAN, speaker, sid) is None:
                continue
            reasons = []
            for source in (nat.HUMAN, system):
                if not corpus.textgrid(source, speaker, sid).is_file():
                    reasons.append(f"{source}: not aligned")
                    continue
                d = durations[(durations.source == source) & (durations.speaker == speaker)
                              & (durations.sentence_id == sid) & (durations.flag != "ok")]
                reasons += [f"{source}: '{w}' {f}" for w, f in zip(d.word, d.flag)][:3]
            rows.append({"split": splits.get(sid, ""), "sentence": sid, "text": text,
                         "why dropped": "; ".join(reasons) or "words differ between human and machine"})
    return pd.DataFrame(rows)


def _start_new_corpus(corpus: nat.Corpus) -> Path:
    """Move the current corpus aside (nothing is deleted) so a new split can be made."""
    target = corpus.root.with_name(f"{corpus.root.name}_old_{time.strftime('%Y%m%d_%H%M%S')}")
    corpus.root.rename(target)
    return target


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _import_uploads(corpus: nat.Corpus, speaker: str, recordings, passage) -> dict:
    """Create the corpus and its fixed split from the uploads, or add only what is not stored yet."""
    if not corpus.stimuli_csv.is_file():
        return nat.import_shared_recordings(corpus, speaker, recordings, passage)
    by_text = {nat.mfa_text(text): sid for sid, text in corpus.text_of().items()}
    new = [r for r in recordings if nat.mfa_text(r[2]) in by_text
           and corpus.audio(nat.HUMAN, speaker, by_text[nat.mfa_text(r[2])]) is None]
    if passage is not None and corpus.audio(nat.CLONE_REF, speaker, "passage") is not None:
        passage = None
    if new:
        return nat.import_shared_recordings(corpus, speaker, new, passage)
    if passage is not None:
        name, data, text = passage
        return nat.import_recordings(
            corpus, [nat._NamedBytes(f"{speaker}__passage{Path(name).suffix.lower()}", data)],
            [nat._NamedBytes(f"{speaker}__passage.txt", text.encode("utf-8"))])
    return {"stimuli": 0, "passages": 0}


def _has_passage(corpus: nat.Corpus) -> bool:
    return bool(corpus.speakers()) and all(
        corpus.audio(nat.CLONE_REF, s, "passage") is not None for s in corpus.speakers())


def _make_voice(corpus: nat.Corpus, system: str, log) -> None:
    """Generate one machine voice for every stimulus and align it, unless it already has word pairs."""
    if system in _systems_with_pairs(corpus, "train"):
        log(f"{system}: already generated and aligned")
        return
    if system in nat.CLONE_SYSTEMS:
        # The 6-12 s cloning prompt is cut from the aligned passage, so align the passage first.
        nat.align_corpus(corpus, [nat.CLONE_REF], log=log)
        nat.generate(corpus, system, device=_device(), speaker_consent=True, log=log)
    else:
        nat.generate(corpus, system, device=_device(), log=log)
    _align_and_rebuild(corpus, [system], log)


def _show_pairs(corpus: nat.Corpus, system: str) -> None:
    pairs = nat.load_pairs(corpus, system) if corpus.pairs_csv.is_file() else pd.DataFrame()
    if pairs.empty:
        return
    a, b, c = st.columns(3)
    a.metric("Word pairs", f"{len(pairs):,}")
    b.metric("Mean diff (human − machine)", f"{1000 * pairs.diff_s.mean():+.0f} ms",
             help="Positive: the machine speaks faster than the person.")
    c.metric("Mean |diff|", f"{1000 * pairs.diff_s.abs().mean():.0f} ms")
    st.dataframe(pairs[["split", "sentence_id", "word", "dur_s_h", "dur_s_m", "diff_s"]].rename(columns={
        "dur_s_h": "human (s)", "dur_s_m": "machine (s)", "diff_s": "diff (s)"}),
        hide_index=True, width="stretch", height=240)


PASSAGE_SECONDS = (120.0, 300.0)   # the protocol asks for a 2-5 minute read-aloud passage
PASSAGE_MIN_SNR_DB = 20.0          # same level at which the app starts to consider denoising
PASSAGE_MAX_CLIPPING = 0.005       # same level as the recording warning in Live and Research
PASSAGE_MAX_BAD_PCT = 5.0          # above a few percent, the alignment needs a look


@st.cache_data(show_spinner="Measuring the cloning passage…", max_entries=8)
def _passage_audio_stats(path: str, modified: float) -> dict:
    """Duration, clipping and VAD-based SNR. `modified` makes a replaced file get measured again."""
    import librosa
    import numpy as np

    audio, rate = nat._load_mono(Path(path))
    stats = {"seconds": len(audio) / rate, "clipping": float(np.mean(np.abs(audio) >= 0.999)),
             "snr_db": float("nan"), "speech_pct": float("nan"), "error": ""}
    y = librosa.resample(audio, orig_sr=rate, target_sr=nat.MFA_SR) if rate != nat.MFA_SR else audio
    try:
        from research import estimate_snr_db, normalize_rms, speech_mask
        from speech_core import run_vad

        normalized = normalize_rms(y)
        mask = speech_mask(len(normalized), run_vad(normalized, nat.MFA_SR))
        stats["snr_db"] = float(estimate_snr_db(normalized, mask, nat.MFA_SR))
        stats["speech_pct"] = 100 * float(mask.mean()) if len(mask) else float("nan")
    except Exception as exc:  # SNR is optional; the other measurements are still valid
        stats["error"] = f"{type(exc).__name__}: {exc}"
    return stats


def _passage_alignment(corpus: nat.Corpus, speaker: str, seconds: float, text: str) -> dict:
    """MFA quality on prosodic units, the same unit and limits used for the test sentences."""
    import difflib

    grid = corpus.textgrid(nat.CLONE_REF, speaker, "passage")
    expected = nat.mfa_text(text).split()
    got = [w["word"] for w in nat.word_intervals(grid, seconds)]
    matcher = difflib.SequenceMatcher(None, expected, got, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    units, _ = nat.sentence_units(grid, text, seconds)
    rows = []
    for unit in units:
        ms = round(unit["dur_s"] * 1000, 1)
        long_ms = (nat.MAX_WORD_S + nat.LONG_PER_EXTRA_WORD_S * (unit["n_tokens"] - 1)) * 1000
        ms_per_akshara = ms / max(unit["n_phones"], 1)
        issue = ("oov" if unit["oov"] else "short" if ms < nat.MIN_WORD_S * 1000 else "long" if ms > long_ms
                 else "squeezed" if ms_per_akshara < nat.COLLAPSE_MS_PER_PHONE else "")
        rows.append({"word": unit["word"], "start (s)": round(unit["start_s"], 2), "duration (ms)": ms,
                     "ms per akshara": round(ms_per_akshara, 0), "issue": issue})
    table = pd.DataFrame(rows, columns=["word", "start (s)", "duration (ms)", "ms per akshara", "issue"])
    return {"expected": len(expected), "matched": matched, "units": len(table),
            "counts": table.issue.value_counts().to_dict(), "table": table}


def _render_passage_check(corpus: nat.Corpus) -> None:
    """Quality of the cloning reference. Shown here only: it never enters any benchmark or test score."""
    import numpy as np

    st.markdown("#### Cloning passage check")
    st.caption("Quality of the reference used to clone the voice. It is not a test recording and is not part "
               "of any ASR, TTS or timing score.")
    speakers = [s for s in corpus.speakers() if corpus.audio(nat.CLONE_REF, s, "passage") is not None]
    if not speakers:
        st.info("No cloning passage saved yet. Add it in step 1 and click Save uploads.")
        return
    for speaker in speakers:
        if len(speakers) > 1:
            st.markdown(f"**{speaker}**")
        path = corpus.audio(nat.CLONE_REF, speaker, "passage")
        stats = _passage_audio_stats(str(path), path.stat().st_mtime)
        snr, speech = stats["snr_db"], stats["speech_pct"]
        columns = st.columns(4)
        columns[0].metric("Duration", f"{stats['seconds'] / 60:.1f} min")
        columns[1].metric("Speech in clip", f"{speech:.0f}%" if np.isfinite(speech) else "n/a")
        columns[2].metric("SNR", f"{snr:.1f} dB" if np.isfinite(snr) else "n/a")
        columns[3].metric("Clipped samples", f"{stats['clipping'] * 100:.2f}%")
        problems = []
        if not PASSAGE_SECONDS[0] <= stats["seconds"] <= PASSAGE_SECONDS[1]:
            problems.append(f"The passage is {stats['seconds'] / 60:.1f} minutes; record 2-5 minutes.")
        if np.isfinite(snr) and snr < PASSAGE_MIN_SNR_DB:
            problems.append(f"SNR is below {PASSAGE_MIN_SNR_DB:.0f} dB; background noise can carry into the clone.")
        if stats["clipping"] >= PASSAGE_MAX_CLIPPING:
            problems.append("The recording may be clipped; lower the microphone level and record it again.")
        if stats["error"]:
            st.caption(f"SNR could not be measured: {stats['error']}")

        text_file = corpus.clone_dir(speaker) / "passage.txt"
        grid = corpus.textgrid(nat.CLONE_REF, speaker, "passage")
        if not grid.is_file() or not text_file.is_file():
            st.caption("MFA has not aligned this passage yet. Run MFA with the cloned voice to see alignment quality.")
        else:
            aligned = _passage_alignment(corpus, speaker, stats["seconds"], text_file.read_text(encoding="utf-8"))
            counts, units = aligned["counts"], max(aligned["units"], 1)
            flagged = sum(count for issue, count in counts.items() if issue)
            columns = st.columns(4)
            columns[0].metric("Transcript words aligned", f"{aligned['matched']} / {aligned['expected']}")
            columns[1].metric("Unknown (OOV) units", counts.get("oov", 0))
            columns[2].metric("Too short or long", counts.get("short", 0) + counts.get("long", 0))
            columns[3].metric("Squeezed units", f"{100 * counts.get('squeezed', 0) / units:.1f}%")
            if aligned["matched"] < aligned["expected"]:
                problems.append("Some transcript words were not aligned; check that passage.txt matches the audio.")
            if 100 * flagged / units > PASSAGE_MAX_BAD_PCT:
                problems.append(f"{flagged} of {aligned['units']} word groups have alignment problems; "
                                "check the transcript and recording.")
            if flagged:
                with st.expander(f"Word groups with alignment problems ({flagged})"):
                    st.dataframe(aligned["table"][aligned["table"].issue != ""], hide_index=True, width="stretch")
        for problem in problems:
            st.warning(problem)
        if not problems and grid.is_file():
            st.success("No passage problems found by these checks.")

        prompt_audio, prompt_text = corpus.clone_dir(speaker) / "prompt.wav", corpus.clone_dir(speaker) / "prompt.txt"
        if prompt_audio.is_file() and prompt_text.is_file():
            y, sr = nat._load_mono(prompt_audio)
            st.markdown(f"**Selected IndicF5 prompt** ({len(y) / sr:.1f} s)")
            st.text(prompt_text.read_text(encoding="utf-8"))
            st.audio(y, sample_rate=sr)
            st.caption("IndicF5 clones from this prompt only. XTTS-v2 uses the whole passage.")
        else:
            st.caption("The IndicF5 prompt is cut from the aligned passage when the IndicF5 clone is first generated.")


def _render_step3(corpus: nat.Corpus, shared) -> None:
    st.markdown("### 3 · MFA word durations")
    st.caption("Sentences are split once into train / dev / test (70 / 15 / 15) and never changed. MFA then "
               "times every word in your recording and in the machine version; diff = human − machine.")
    recordings, passage, unmatched = _shared_recordings(shared)
    if unmatched:
        st.warning("No transcript for: " + ", ".join(unmatched[:10]))
    existing = corpus.speakers() if corpus.stimuli_csv.is_file() else []
    left, right = st.columns([1, 2])
    speaker = left.text_input("Speaker ID", value=existing[0] if existing else "S01", key="nat_speaker").strip()
    label = "Save uploads to the corpus" if existing else "Create the train/dev/test split from the uploads"
    if right.button(label, disabled=not (recordings or passage), key="nat_import", width="stretch"):
        try:
            counts = _import_uploads(corpus, speaker, recordings, passage)
            st.success(f"Saved {counts['stimuli']} recording(s) and {counts['passages']} cloning passage(s).")
        except Exception as exc:
            st.error(f"{type(exc).__name__}: {exc}")
    if not corpus.stimuli_csv.is_file():
        st.info("Upload at least three recordings with transcripts in step 1, then create the split.")
        return
    split_counts = pd.Series(corpus.splits()).value_counts().reindex(nat.SPLITS, fill_value=0)
    st.caption("Split: " + " · ".join(f"{name} {count}" for name, count in split_counts.items()))
    blocked = False
    for issue in nat.validate_corpus(corpus):
        if issue["level"] == "error":
            st.error(issue["message"])
            blocked = True

    has_passage = _has_passage(corpus)
    left, right = st.columns(2)
    clone_system = left.selectbox("Cloning model", list(nat.CLONE_SYSTEMS), key="nat_clone_system",
                                  format_func={"clone-indicf5": "IndicF5 (Hindi)", "clone-xtts": "XTTS-v2"}.get)
    consent = right.checkbox("Every speaker gave permission to clone their voice", key="nat_clone_consent")
    can_clone = has_passage and consent and not blocked
    voices = {clone_system: "Your cloned voice (recommended)", BASELINE: "Generic MMS voice"}
    if "nat_voice" in st.session_state and st.session_state["nat_voice"] not in voices:
        st.session_state.pop("nat_voice")  # cloning model changed
    voice = st.radio("Machine voice", list(voices), format_func=voices.get, horizontal=True, key="nat_voice",
                     index=0 if has_passage else 1,
                     help="The clone copies your voice from the separate passage only, so the diff measures "
                          "timing rather than a different voice.")
    if voice in nat.CLONE_SYSTEMS and not has_passage:
        st.caption("Cloning needs the passage: add it in step 1 and click Save uploads above.")
    if st.button("Run MFA: generate machine speech → align both → compute diff", type="primary",
                 key="nat_run_base", width="stretch", disabled=voice in nat.CLONE_SYSTEMS and not can_clone):
        _run("Word durations", lambda log: _make_voice(corpus, voice, log))
    _show_pairs(corpus, voice)
    have = _usable(corpus, voice)
    if any(have.values()):
        st.caption(f"Usable sentences for {voice}: train {have['train']} · dev {have['dev']} · "
                   f"test {have['test']} ({have['train_words']} train words). Step 4 needs at least "
                   "5 train and 2 dev sentences; 30+ sentences give meaningful results.")
        dropped = _dropped(corpus, voice)
        if not dropped.empty:
            st.markdown(f"**{len(dropped)} recorded sentence(s) dropped** (one bad word drops the whole sentence)")
            st.dataframe(dropped, hide_index=True, width="stretch")
    with st.popover("Start a new corpus"):
        st.caption("The split is locked once made, so more sentences need a new corpus. The current one is "
                   f"renamed to {corpus.root.name}_old_<time>; nothing is deleted.")
        if st.button("Set this corpus aside and start again", key="nat_new_corpus", type="primary"):
            try:
                st.success(f"Moved to {_start_new_corpus(corpus)}. Upload the new sentences in step 1.")
                st.rerun()
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")
    if corpus.pairs_csv.is_file():
        st.download_button("Download pairs.csv", corpus.pairs_csv.read_bytes(), "pairs.csv", "text/csv",
                           key="nat_dl_pairs")
    if st.toggle("Check the cloning passage", key="nat_passage_check"):
        _render_passage_check(corpus)
    if st.toggle("Check the alignment of one sentence", key="nat_insp_on"):
        _render_inspector(corpus)


def _render_step4(corpus: nat.Corpus) -> None:
    st.markdown("### 4 · Feed the diff back")
    st.caption("Each method learns from train sentences, picks its settings on dev, and never sees test. "
               "If a voice from step 3 is missing, it is generated and aligned first.")
    started = bool(_systems_with_pairs(corpus, "train"))
    clone_system = st.session_state.get("nat_clone_system", nat.CLONE_SYSTEMS[0])
    can_clone = (_has_passage(corpus) and st.session_state.get("nat_clone_consent", False)
                 and not nat.has_errors(nat.validate_corpus(corpus)))
    left, right = st.columns(2)
    with left:
        st.markdown("**Fine-tune MMS (generic voice).** The diff gives the human word lengths that train "
                    "MMS's duration predictor.")
        ft_gap = _shortfall(corpus, BASELINE, "finetune") if BASELINE in _systems_with_pairs(corpus) else ""
        if st.button("Fine-tune MMS timing", type="primary", disabled=not started or bool(ft_gap),
                     key="nat_run_ft", width="stretch"):
            def run_ft(log):
                import mms_finetune
                _make_voice(corpus, BASELINE, log)
                mms_finetune.fine_tune_duration_predictor(corpus, device=_device(), log=log)
                nat.generate(corpus, FINE_TUNED, device=_device(), force=True, log=log)
                return _align_and_rebuild(corpus, [FINE_TUNED], log)
            _run("Fine-tuning", run_ft)
        if ft_gap:
            st.caption(ft_gap)
    with right:
        st.markdown("**Correct the cloned voice.** The cloner has no trainable word timing, so the diff trains "
                    "a correction that stretches each word to the human length.")
        cl_gap = _shortfall(corpus, clone_system, "correct") if clone_system in _systems_with_pairs(corpus) else ""
        if st.button("Correct clone timing", type="primary", disabled=not (started and can_clone) or bool(cl_gap),
                     key="nat_run_clone", width="stretch"):
            def run_clone(log):
                _make_voice(corpus, clone_system, log)
                model, _ = nat.train_duration_model(nat.load_pairs(corpus, clone_system))
                model.save(corpus.model_path(clone_system), {"system": clone_system, "word_model": model.word_kind,
                                                             "pause_model": model.pause_kind, **model.trained_on})
                log(f"correction chosen on dev: word={model.word_kind}, pause={model.pause_kind}")
                if not model.trained_on.get("beats_no_correction_on_dev", True):
                    log("No correction beat the clone's own timing on dev, so the audio is left unchanged.")
                nat.correct_system(corpus, clone_system, log=log)
                return _align_and_rebuild(corpus, [f"{clone_system}+dur"], log)
            _run("Clone timing correction", run_clone)
        if cl_gap:
            st.caption(cl_gap)
        elif not can_clone:
            st.caption("Needs the cloning passage and the permission tick in step 3.")
    if not started:
        st.caption("Run step 3 first.")


def _render_step5(corpus: nat.Corpus) -> None:
    st.markdown("### 5 · Evaluate on the test split")
    valid = sorted(_systems_with_pairs(corpus, "test"))
    if not valid:
        st.caption("Run step 3 first.")
        return
    report_tab, listen_tab, votes_tab = st.tabs(["Report", "Listening test", "Listening results"])
    with report_tab:
        chosen = st.multiselect("Systems to score", valid, default=valid, key="nat_eval_systems")
        voice = st.toggle("Include speaker similarity, UTMOS and deepfake score (downloads models)", value=True,
                          key="nat_eval_acoustic")
        if st.button("Evaluate", type="primary", disabled=not chosen, key="nat_eval", width="stretch"):
            _run("Evaluating", lambda log: nat.evaluate(corpus, chosen, "test", acoustic=voice, log=log))
        path = corpus.root / "eval" / "report_test.csv"
        if path.is_file():
            report = pd.read_csv(path)
            shown = report[[c for c in REPORT_COLUMNS if c in report.columns]].rename(columns=REPORT_COLUMNS)
            st.dataframe(shown, hide_index=True, width="stretch")
            st.altair_chart(alt.Chart(shown).mark_bar().encode(
                x=alt.X("word timing error (ms):Q"), y=alt.Y("system:N", sort="x", title=None)), width="stretch")
            st.caption("Lower timing error and higher rhythm match = closer to the human. Deepfake score near 0 "
                       "means the detector thinks it sounds human.")
            st.download_button("Download full report", path.read_bytes(), path.name, "text/csv", key="nat_dl_report")
    with listen_tab:
        cloned = [s for s in valid if s.startswith("clone-") and not s.endswith("+oracle")]
        kit = st.multiselect("Systems in the listening test", [s for s in valid if not s.endswith("+oracle")],
                             default=cloned or valid, key="nat_kit_systems",
                             help="Cloned voices by default: with a generic voice, listeners find the real "
                                  "person by the voice alone, which says nothing about timing.")
        if st.button("Build listening test", disabled=not kit, key="nat_kit", width="stretch"):
            _run("Listening test", lambda log: log(f"{len(nat.build_listening_test(corpus, kit))} trials"))
        _render_listening(corpus)
    with votes_tab:
        _render_listening_results(corpus)


def render_naturalness_mode(shared=None) -> None:
    corpus = nat.Corpus(nat.DEFAULT_ROOT)
    _render_step3(corpus, shared)
    if not corpus.stimuli_csv.is_file():
        return
    _render_step4(corpus)
    _render_step5(corpus)
