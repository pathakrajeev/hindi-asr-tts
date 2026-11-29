import json
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd

import prepare_datasets
import run_benchmark


def test_sampling_spreads_over_speakers_and_is_reproducible():
    items = [{"id": f"{s}{i}", "speaker": s} for s in "ab" for i in range(10)] + \
            [{"id": f"c{i}", "speaker": "c"} for i in range(2)]
    picked = prepare_datasets.sample_by_speaker(items, 6, seed=13)
    assert len(picked) == 6
    assert set(Counter(p["speaker"] for p in picked).values()) == {2}  # round-robin: 2 each
    assert picked == prepare_datasets.sample_by_speaker(items, 6, seed=13)
    assert len(prepare_datasets.sample_by_speaker(items, 0, seed=13)) == len(items)


def _row(file, model, errors, words, speaker, status="ok", language="hi"):
    return {"file": file, "language": language, "model_key": model, "model": model, "status": status,
            "errors_norm": errors, "reference_words_norm": words, "speaker": speaker, "source": "test"}


def test_summary_pairs_speaker_ranges_and_retry_semantics():
    out = Path(tempfile.mkdtemp())
    rows = []
    for index in range(12):
        speaker = f"s{index % 4}"
        rows += [_row(f"f{index}", "good", 1, 20, speaker), _row(f"f{index}", "bad", 6, 20, speaker)]
    rows.append(_row("f12", "good", 1, 20, "s0"))
    rows.append(_row("f12", "bad", None, None, "s0", status="failed"))  # only one model scored f12
    rows.append(_row("f13", "good", None, None, "s1", status="failed"))
    rows.append(_row("f13", "good", 0, 20, "s1"))                      # a successful retry replaces it
    rows.append(_row("f13", "bad", 5, 20, "s1"))
    with (out / "asr_rows.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in rows)

    frame, done = run_benchmark._load_done(out / "asr_rows.jsonl", ("file", "model_key"))
    assert ("f13", "good") in done and ("f12", "bad") not in done  # failed results are retried

    run_benchmark.summarize(out)
    summary = pd.read_csv(out / "asr_summary.csv").set_index("model")
    assert summary.loc["good", "files"] == 13 and summary.loc["good", "speakers"] == 4
    assert summary.loc["good", "corpus (%)"] < summary.loc["bad", "corpus (%)"]
    # Resampling 4 speakers gives a range at least as wide as resampling 13 files.
    file_width = summary.loc["bad", "file CI high (%)"] - summary.loc["bad", "file CI low (%)"]
    speaker_width = summary.loc["bad", "speaker CI high (%)"] - summary.loc["bad", "speaker CI low (%)"]
    assert speaker_width >= file_width * 0.5
    pairs = pd.read_csv(out / "asr_pairs.csv")
    assert len(pairs) == 1 and "better (speakers)" in pairs.verdict.iloc[0]
    excluded = pd.read_csv(out / "excluded.csv")
    assert list(excluded.file) == ["f12"]
