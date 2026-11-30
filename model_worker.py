"""Out-of-process model backends (Qwen3-ASR, Srota, Omnilingual ASR, Indic Parler-TTS, IndicF5).

These models pin dependencies that conflict with the main app (Maya pins transformers 5.6.2):
qwen-asr, fairseq2/omnilingual-asr and parler-tts each want their own transformers/torch versions.
So each one can run in its own virtual environment as a long-lived worker:

    <env python> model_worker.py --serve

The app talks to the worker over stdin/stdout, one JSON object per line. The worker loads the
model once ("load"), then serves "asr" / "tts" requests, so the app can time loading separately
from inference (latency and RTF exclude model load, as for the in-process models).

Set the interpreter per backend group (see ENV_PYTHON). If the variable is not set, the backend
runs inside the app process instead, which only works if its packages are installed there.

Like voice_clone.py, this file imports nothing from the app, so only the backend's own packages
are needed in each environment.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

RESPONSE_PREFIX = "@@MODEL_WORKER@@ "

# Model IDs and revisions. Override with environment variables when a newer checkpoint is wanted;
# record the value you used in the paper.
QWEN3_ASR_MODEL_ID = os.getenv("QWEN3_ASR_MODEL_ID", "Qwen/Qwen3-ASR-1.7B")
QWEN3_ASR_REVISION = os.getenv("QWEN3_ASR_REVISION") or None  # TODO pin before reported runs
SROTA_MODEL_ID = os.getenv("SROTA_MODEL_ID", "Surajgameramp/srota")
SROTA_REVISION = os.getenv("SROTA_REVISION") or None  # TODO pin before reported runs
OMNI_ASR_MODEL_CARD = os.getenv("OMNI_ASR_MODEL_CARD", "")  # empty = choose from the GPU (omni_model_card)


def omni_model_card(device: str) -> str:
    """OMNI_ASR_MODEL_CARD if set. Otherwise the 3B model where it fits in bfloat16, and the 1B model
    on GPUs without bfloat16 (T4): 3B in float32 needs ~12 GB of weights alone, which a 16 GB T4
    cannot hold beside anything else. Report the card you used in the paper."""
    if OMNI_ASR_MODEL_CARD:
        return OMNI_ASR_MODEL_CARD
    if device.startswith("cuda") and not _bf16_supported():
        return "omniASR_LLM_1B"
    return "omniASR_LLM_3B"
PARLER_MODEL_ID = os.getenv("PARLER_MODEL_ID", "ai4bharat/indic-parler-tts")
PARLER_REVISION = os.getenv("PARLER_REVISION") or None  # TODO pin before reported runs
INDICF5_MODEL_ID = "ai4bharat/IndicF5"
INDICF5_REVISION = "fb652a96e508091045890dae5bb99fe511facbcf"  # same pin as voice_clone.py

BACKENDS = {
    "qwen3-asr": {"kind": "asr", "env": "QWEN_ASR_PYTHON", "install": "pip install -U qwen-asr"},
    "srota": {"kind": "asr", "env": "QWEN_ASR_PYTHON", "install": "pip install -U qwen-asr"},
    "omnilingual-asr": {"kind": "asr", "env": "OMNI_ASR_PYTHON",
                        "install": "pip install omnilingual-asr   (Linux only; needs fairseq2 and libsndfile)"},
    "indic-parler-tts": {"kind": "tts", "env": "PARLER_TTS_PYTHON",
                         "install": "pip install git+https://github.com/huggingface/parler-tts.git soundfile"},
    "indicf5-tts": {"kind": "tts", "env": "VOICE_CLONE_PYTHON",
                    "install": "bash setup_clone_env.sh /opt/clone-env   (Python 3.10 + requirements-clone.txt)"},
}

# Variety codes used by the app -> each backend's language argument.
QWEN_LANGUAGE = {"hi": "Hindi", "hi-en": None, "sa": None}  # None = automatic language detection
OMNI_LANGUAGE = {"hi": "hin_Deva", "hi-en": "hin_Deva", "sa": "san_Deva"}

# Indic Parler-TTS named speakers (model card "recommended speakers"). Female Hindi voice by default,
# matching the female voices used for Bulbul (Priya) and Maya (Ahana).
PARLER_DEFAULT_SPEAKER = {"hi": "Divya", "hi-en": "Divya", "sa": "Aryan"}
PARLER_SPEAKERS = {"hi": ["Divya", "Rohit"], "hi-en": ["Divya", "Rohit"], "sa": ["Aryan"]}
PARLER_DESCRIPTION = ("{speaker} speaks at a moderate pace with a moderate pitch, in a clear, close-sounding "
                      "recording with very little background noise.")
PARLER_MAX_CHARS = 200
TTS_SEED = 20260906


def _device(requested: str | None) -> str:
    if requested:
        return requested
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _bf16_supported() -> bool:
    import torch

    return torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)


def _half_dtype(device: str):
    """bfloat16 on GPUs that support it (Ampere and newer, e.g. L4/A10/A100), float16 on older
    GPUs such as the T4, float32 on CPU."""
    import torch

    if not device.startswith("cuda"):
        return torch.float32
    return torch.bfloat16 if _bf16_supported() else torch.float16


def _sentence_chunks(text: str, max_chars: int) -> list[str]:
    import re

    sentences = [s.strip() for s in re.split(r"(?<=[।॥!?.])\s+", " ".join(text.split())) if s.strip()]
    chunks, current = [], ""
    for sentence in sentences:
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------- backends
# Each loader returns an object with transcribe(paths, language) -> list[str] (ASR) or
# synthesize(text, language, options) -> (float32 audio, sample rate) (TTS).


class _QwenASR:
    def __init__(self, model_id: str, revision: str | None, device: str):
        import torch
        from qwen_asr import Qwen3ASRModel

        kwargs = {"dtype": _half_dtype(device),
                  "device_map": device, "max_inference_batch_size": 4, "max_new_tokens": 448}
        if revision:
            kwargs["revision"] = revision
        self.model = Qwen3ASRModel.from_pretrained(model_id, **kwargs)

    def transcribe(self, paths: list[str], language: str) -> list[str]:
        results = self.model.transcribe(audio=list(paths), language=QWEN_LANGUAGE.get(language))
        return [str(getattr(r, "text", r) or "").strip() for r in results]


class _OmniASR:
    def __init__(self, device: str):
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

        import torch

        card = omni_model_card(device)
        kwargs = {"model_card": card}
        if device:
            kwargs["device"] = device
        dtype = "bfloat16"
        if device.startswith("cuda") and not _bf16_supported():
            # The pipeline defaults to bfloat16, which GPUs such as the T4 lack; float32 is the
            # numerically safe choice for an LLM decoder (float16 can overflow).
            kwargs["dtype"] = torch.float32
            dtype = "float32"
        try:
            self.pipeline = ASRInferencePipeline(**kwargs)
        except TypeError:  # releases without the device/dtype arguments pick them themselves
            self.pipeline = ASRInferencePipeline(model_card=card)
            dtype = "pipeline default"
        self.detail = f"{card}, {dtype}"

    def transcribe(self, paths: list[str], language: str) -> list[str]:
        code = OMNI_LANGUAGE.get(language, "hin_Deva")
        results = self.pipeline.transcribe(list(paths), lang=[code] * len(paths), batch_size=1)
        return [str(getattr(r, "text", r) or "").strip() for r in results]


class _ParlerTTS:
    def __init__(self, device: str):
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        kwargs = {"revision": PARLER_REVISION} if PARLER_REVISION else {}
        token = os.getenv("HF_TOKEN") or None
        self.device = device
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(
            PARLER_MODEL_ID, token=token, **kwargs).to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(PARLER_MODEL_ID, token=token, **kwargs)
        self.description_tokenizer = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)
        self.sr = int(self.model.config.sampling_rate)

    def synthesize(self, text: str, language: str, options: dict):
        import numpy as np
        import torch

        speaker = options.get("parler_speaker") or PARLER_DEFAULT_SPEAKER.get(language, "Divya")
        description = self.description_tokenizer(PARLER_DESCRIPTION.format(speaker=speaker),
                                                 return_tensors="pt").to(self.device)
        silence = np.zeros(int(0.18 * self.sr), dtype=np.float32)
        parts = []
        torch.manual_seed(TTS_SEED)
        with torch.inference_mode():
            for chunk in _sentence_chunks(text, PARLER_MAX_CHARS):
                prompt = self.tokenizer(chunk, return_tensors="pt").to(self.device)
                audio = self.model.generate(
                    input_ids=description.input_ids, attention_mask=description.attention_mask,
                    prompt_input_ids=prompt.input_ids, prompt_attention_mask=prompt.attention_mask,
                )
                parts += [audio.float().cpu().numpy().squeeze(), silence]
        if not parts:
            raise RuntimeError("Indic Parler-TTS produced no audio for this text.")
        return np.concatenate(parts[:-1]).astype(np.float32), self.sr


class _IndicF5TTS:
    """IndicF5 as a fixed-voice TTS: every sentence uses the same reference prompt (not cloning a
    test speaker). Set INDICF5_REF_WAV (6-12 s clean prompt) and INDICF5_REF_TEXT (its exact text)."""

    def __init__(self, device: str, config: dict):
        from transformers import AutoModel

        self.ref_wav = config.get("ref_wav") or os.getenv("INDICF5_REF_WAV", "")
        self.ref_text = config.get("ref_text") or os.getenv("INDICF5_REF_TEXT", "")
        if not self.ref_wav or not Path(self.ref_wav).is_file() or not self.ref_text.strip():
            raise RuntimeError("IndicF5 TTS needs a reference voice: set INDICF5_REF_WAV to a 6-12 s WAV file "
                               "and INDICF5_REF_TEXT to its exact transcript.")
        self.model = AutoModel.from_pretrained(INDICF5_MODEL_ID, revision=INDICF5_REVISION, trust_remote_code=True,
                                               token=os.getenv("HF_TOKEN") or None)
        if device.startswith("cuda"):
            self.model = self.model.to(device)

    def synthesize(self, text: str, language: str, options: dict):
        import numpy as np

        audio = np.asarray(self.model(text, ref_audio_path=self.ref_wav, ref_text=self.ref_text))
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        return audio.astype(np.float32), 24_000


def load_backend(engine: str, device: str | None, config: dict | None = None):
    device = _device(device)
    config = config or {}
    if engine == "qwen3-asr":
        return _QwenASR(QWEN3_ASR_MODEL_ID, QWEN3_ASR_REVISION, device)
    if engine == "srota":
        return _QwenASR(SROTA_MODEL_ID, SROTA_REVISION, device)
    if engine == "omnilingual-asr":
        return _OmniASR(device)
    if engine == "indic-parler-tts":
        return _ParlerTTS(device)
    if engine == "indicf5-tts":
        return _IndicF5TTS(device, config)
    raise ValueError(f"Unknown worker backend {engine!r}; choose from {sorted(BACKENDS)}")


# ---------------------------------------------------------------- serving (runs in the model env)


def _handle(state: dict, request: dict) -> dict:
    op = request.get("op")
    started = time.perf_counter()
    if op == "load":
        state["backend"] = load_backend(request["engine"], request.get("device"), request.get("config"))
        return {"ok": True, "seconds": time.perf_counter() - started,
                "detail": getattr(state["backend"], "detail", "")}
    backend = state.get("backend")
    if backend is None:
        raise RuntimeError("No model loaded; send a load request first.")
    if op == "asr":
        texts = backend.transcribe(request["paths"], request.get("language", "hi"))
        return {"ok": True, "texts": texts, "seconds": time.perf_counter() - started}
    if op == "tts":
        import soundfile as sf

        audio, sr = backend.synthesize(request["text"], request.get("language", "hi"), request.get("options") or {})
        seconds = time.perf_counter() - started
        sf.write(request["out"], audio, sr, subtype="FLOAT")
        return {"ok": True, "sr": int(sr), "seconds": seconds}
    raise ValueError(f"Unknown op {op!r}")


def serve() -> None:
    """Read one JSON request per line from stdin; answer on the real stdout with RESPONSE_PREFIX.
    Library output is redirected to stderr so it cannot corrupt the protocol."""
    out = sys.stdout
    sys.stdout = sys.stderr
    state: dict = {}
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if request.get("op") == "close":
                break
            response = _handle(state, request)
        except Exception as exc:
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                        "import_error": isinstance(exc, ImportError)}
        out.write(RESPONSE_PREFIX + json.dumps(response, ensure_ascii=False) + "\n")
        out.flush()


# ---------------------------------------------------------------- client (runs in the app)


class _InProcessWorker:
    def __init__(self, engine: str, device: str, config: dict | None):
        self.engine = engine
        self.state: dict = {}
        try:
            response = _handle(self.state, {"op": "load", "engine": engine, "device": device, "config": config})
            self.detail = response.get("detail", "")
        except ImportError as exc:
            info = BACKENDS[engine]
            raise RuntimeError(
                f"{engine} is not installed in the app environment ({exc}). It needs its own environment: "
                f"create a virtualenv, run `{info['install']}` in it, and set {info['env']} to that "
                "environment's python. See MODELS.md."
            ) from exc

    def request(self, payload: dict) -> dict:
        return _handle(self.state, payload)

    def close(self) -> None:
        self.state.clear()


class _SubprocessWorker:
    def __init__(self, engine: str, device: str, config: dict | None, python: str):
        self.engine = engine
        self.python = python
        self.lock = threading.Lock()
        self.log = tempfile.NamedTemporaryFile("w+", suffix=f"-{engine}.log", delete=False, encoding="utf-8")
        self.proc = subprocess.Popen(
            [python, str(Path(__file__).resolve()), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, encoding="utf-8", errors="replace",
        )
        try:
            response = self.request({"op": "load", "engine": engine, "device": device, "config": config or {}})
        except BaseException:
            # A failed load never reaches the worker registry, so nothing else could stop this
            # process: it would keep its partly loaded model on the GPU (an orphaned worker held
            # 10.9 GB on a T4 after an out-of-memory load and made the next model fail).
            self.close()
            raise
        self.detail = response.get("detail", "")

    def _log_tail(self, lines: int = 30) -> str:
        try:
            self.log.flush()
            return "\n".join(deque(Path(self.log.name).read_text(encoding="utf-8", errors="replace").splitlines(),
                                   maxlen=lines))
        except OSError:
            return ""

    def request(self, payload: dict) -> dict:
        with self.lock:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.engine} worker exited (code {self.proc.returncode}):\n{self._log_tail()}")
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            for line in self.proc.stdout:
                if line.startswith(RESPONSE_PREFIX):
                    response = json.loads(line[len(RESPONSE_PREFIX):])
                    break
            else:
                raise RuntimeError(f"{self.engine} worker stopped without answering ({self.python}):\n"
                                   f"{self._log_tail()}")
        if not response.get("ok"):
            hint = ""
            if response.get("import_error"):
                info = BACKENDS[self.engine]
                hint = f" Install it in {self.python}: {info['install']}."
            raise RuntimeError(f"{self.engine} worker error: {str(response.get('error')).rstrip('.')}.{hint}")
        return response

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(json.dumps({"op": "close"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=30)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            self.proc.kill()
        finally:
            self.log.close()
            Path(self.log.name).unlink(missing_ok=True)


_WORKERS: dict[str, object] = {}
_WORKERS_LOCK = threading.Lock()


def get_worker(engine: str, device: str | None = None, config: dict | None = None):
    """Start (or reuse) the worker for engine. One live worker per engine; a different device
    restarts it."""
    if engine not in BACKENDS:
        raise ValueError(f"Unknown worker backend {engine!r}")
    device = _device(device)
    key = f"{engine}@{device}"
    with _WORKERS_LOCK:
        worker = _WORKERS.get(engine)
        if worker is not None and getattr(worker, "key", None) == key:
            return worker
        if worker is not None:
            worker.close()
            _WORKERS.pop(engine, None)
        python = os.getenv(BACKENDS[engine]["env"])
        if python and not Path(python).is_file():
            raise RuntimeError(f"{BACKENDS[engine]['env']} points to {python}, which does not exist.")
        worker = _SubprocessWorker(engine, device, config, python) if python else _InProcessWorker(engine, device, config)
        worker.key = key
        _WORKERS[engine] = worker
        return worker


def live_engines() -> list[str]:
    """Engines that currently have a loaded worker (in a subprocess or in this process)."""
    with _WORKERS_LOCK:
        return list(_WORKERS)


def close_worker(engine: str) -> None:
    with _WORKERS_LOCK:
        worker = _WORKERS.pop(engine, None)
    if worker is not None:
        worker.close()


def transcribe(engine: str, paths: list[str], language: str, device: str | None = None) -> list[str]:
    return get_worker(engine, device).request({"op": "asr", "paths": list(paths), "language": language})["texts"]


def synthesize(engine: str, text: str, language: str, device: str | None = None,
               options: dict | None = None):
    """Returns (float32 audio, sample rate, inference seconds)."""
    import numpy as np
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
        out = handle.name
    try:
        response = get_worker(engine, device).request(
            {"op": "tts", "text": text, "language": language, "out": out, "options": options or {}})
        audio, sr = sf.read(out, dtype="float32", always_2d=False)
    finally:
        Path(out).unlink(missing_ok=True)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.asarray(audio, np.float32), int(sr), float(response["seconds"])


if __name__ == "__main__":
    if "--serve" in sys.argv[1:]:
        serve()
    else:
        print(__doc__)
