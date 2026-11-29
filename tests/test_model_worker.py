import io
import json
import sys
from unittest.mock import patch

import numpy as np
import soundfile as sf

import model_worker


class _FakeASR:
    def transcribe(self, paths, language):
        return [f"{language}:{len(paths)}"] * len(paths)


class _FakeTTS:
    def synthesize(self, text, language, options):
        return np.full(1600, 0.1, np.float32), 16000


def test_serve_protocol_ignores_library_output():
    requests = "\n".join(json.dumps(r) for r in [
        {"op": "load", "engine": "qwen3-asr"},
        {"op": "asr", "paths": ["a.wav", "b.wav"], "language": "hi"},
        {"op": "close"},
    ]) + "\n"
    out = io.StringIO()

    def noisy_load(*_args):
        print("library chatter that must not reach the protocol stream")
        return _FakeASR()

    with patch.object(model_worker, "load_backend", noisy_load), \
            patch.object(sys, "stdin", io.StringIO(requests)), patch.object(sys, "stdout", out), \
            patch.object(sys, "stderr", io.StringIO()):
        model_worker.serve()
    lines = out.getvalue().splitlines()
    assert all(line.startswith(model_worker.RESPONSE_PREFIX) for line in lines)
    responses = [json.loads(line[len(model_worker.RESPONSE_PREFIX):]) for line in lines]
    assert responses[0]["ok"] and responses[1]["texts"] == ["hi:2", "hi:2"]


def test_serve_reports_errors_without_dying():
    requests = json.dumps({"op": "asr", "paths": []}) + "\n"
    out = io.StringIO()
    with patch.object(sys, "stdin", io.StringIO(requests)), patch.object(sys, "stdout", out):
        model_worker.serve()
    response = json.loads(out.getvalue().splitlines()[0][len(model_worker.RESPONSE_PREFIX):])
    assert not response["ok"] and "No model loaded" in response["error"]


def test_in_process_tts_roundtrip(monkeypatch):
    monkeypatch.delenv("PARLER_TTS_PYTHON", raising=False)
    with patch.object(model_worker, "load_backend", lambda *_a: _FakeTTS()):
        try:
            audio, sr, seconds = model_worker.synthesize("indic-parler-tts", "नमस्ते", "hi", "cpu")
        finally:
            model_worker.close_worker("indic-parler-tts")
    assert sr == 16000 and len(audio) == 1600 and seconds >= 0
    assert np.allclose(audio, 0.1, atol=1e-6)


def test_missing_package_gives_install_hint(monkeypatch):
    monkeypatch.delenv("OMNI_ASR_PYTHON", raising=False)

    def missing(*_a):
        raise ImportError("No module named 'omnilingual_asr'")

    with patch.object(model_worker, "load_backend", missing):
        try:
            model_worker.get_worker("omnilingual-asr", "cpu")
        except RuntimeError as exc:
            assert "OMNI_ASR_PYTHON" in str(exc)
        else:
            raise AssertionError("expected RuntimeError")


def test_sentence_chunks_respect_limit():
    text = "पहला वाक्य। " * 40
    chunks = model_worker._sentence_chunks(text, 50)
    assert chunks and all(len(c) <= 50 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_every_engine_is_wired():
    import research

    for key in research.ASR_ENGINES:
        assert key in research.ASR_RUNNERS and key in research._SUPPORT and key in research.ASR_COLORS
    for key in research.TTS_ENGINES:
        assert key in research._SUPPORT
        assert key in research.TTS_RUNNERS or key == "maya2-native"
    for key in model_worker.BACKENDS:
        assert key in research.LOADERS


def test_make_room_on_gpu_frees_others_only_when_needed():
    import research

    released = []
    with patch.object(research, "_LOADED", {"koyal", "indic-conformer-ctc", "maya2-native"}), \
            patch.object(research, "release", lambda key: released.append(key)), \
            patch.object(model_worker, "live_engines", lambda: ["omnilingual-asr"]), \
            patch.object(model_worker, "close_worker", lambda engine: released.append(engine)), \
            patch.object(research.torch.cuda, "is_available", lambda: False):
        with patch.object(research, "_gpu_free_gb", lambda: 20.0):  # plenty free: keep everything
            assert research.make_room_on_gpu("tara") == []
        with patch.object(research, "_gpu_free_gb", lambda: 0.5):   # tight: free all others
            out = research.make_room_on_gpu("indic-conformer-rnnt")
    # RNNT shares the CTC loader, so the CTC model stays; everything else is released.
    assert "indic-conformer-ctc" not in out
    assert set(out) == {"koyal", "maya2-native", "omnilingual-asr"} == set(released)
    assert research._needed_gb("indic-conformer-rnnt") == 0.0
    assert research._needed_gb("omnilingual-asr") == 11.0
