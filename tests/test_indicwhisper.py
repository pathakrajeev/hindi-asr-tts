import io
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

import indicwhisper


def _fake_archive() -> bytes:
    buffer = io.BytesIO()
    folder = "hindi_models/whisper-medium-hi_alldata_multigpu"
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{folder}/config.json", '{"d_model": 1024}')
        archive.writestr(f"{folder}/pytorch_model.bin", b"weights" * 1000)
        archive.writestr(f"{folder}/tokenizer_config.json", "{}")
        archive.writestr(f"{folder}/rng_state_0.pth", b"skip")            # training state: skipped
        archive.writestr(f"{folder}/trainer_state.json", "{}")            # skipped
        archive.writestr("hindi_models/whisper-large-hi-noldcil/config.json", "{}")  # other model: skipped
    return buffer.getvalue()


class _LocalRangeFile(io.BytesIO):
    """Stands in for the HTTP range reader."""

    def __init__(self, data: bytes):
        super().__init__(data)


def test_downloads_only_the_needed_model_files_once():
    data = _fake_archive()
    root = Path(tempfile.mkdtemp())
    calls = []

    def fake_range_file(url, timeout=120):
        calls.append(url)
        return _LocalRangeFile(data)

    with patch.object(indicwhisper, "cache_root", lambda: root), \
            patch.object(indicwhisper, "_HttpRangeFile", fake_range_file):
        target = indicwhisper.ensure_model("hi", log=lambda _m: None)
        assert sorted(p.name for p in target.iterdir()) == [
            indicwhisper.COMPLETE_MARKER, "config.json", "pytorch_model.bin", "tokenizer_config.json"]
        assert (target / "pytorch_model.bin").read_bytes() == b"weights" * 1000
        assert indicwhisper.is_downloaded("hi")
        assert indicwhisper.ensure_model("hi", log=lambda _m: None) == target  # cached: no second download
    assert len(calls) == 1 and calls[0].endswith("/hindi_models.zip")


def test_unconfigured_models_are_skipped_not_failed(monkeypatch):
    import research

    monkeypatch.setenv("INDICWHISPER_AUTO_DOWNLOAD", "0")
    with patch.object(research, "INDICWHISPER_HI_MODEL", ""):
        ready, note = research.engine_ready("indicwhisper-hi")
        assert not ready and "INDICWHISPER_HI_MODEL" in note
    monkeypatch.setenv("INDICWHISPER_AUTO_DOWNLOAD", "1")
    with patch.object(research, "INDICWHISPER_HI_MODEL", ""):
        assert research.engine_ready("indicwhisper-hi") == (True, "")       # downloads on first use
    monkeypatch.delenv("INDICF5_REF_WAV", raising=False)
    monkeypatch.delenv("INDICF5_REF_TEXT", raising=False)
    ready, note = research.engine_ready("indicf5-tts")
    assert not ready and "INDICF5_REF_WAV" in note
    monkeypatch.setenv("PARLER_TTS_PYTHON", "/nonexistent/python")
    ready, note = research.engine_ready("indic-parler-tts")
    assert not ready and "Not installed" in note
    assert research.engine_ready("koyal") == (True, "")
