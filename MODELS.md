# Added ASR and TTS models

| Key | Model | Type | Varieties run | How it runs |
|---|---|---|---|---|
| `indicwhisper-hi` | AI4Bharat IndicWhisper, Hindi checkpoint | ASR | hi, hi-en | In the app (transformers) |
| `indicwhisper-sa` | AI4Bharat IndicWhisper, Sanskrit checkpoint | ASR | sa | In the app (transformers) |
| `tara` | Trelis/tara (Whisper large-v3, Hinglish) | ASR | hi, hi-en | In the app (transformers) |
| `qwen3-asr` | Qwen/Qwen3-ASR-1.7B | ASR | hi, hi-en | Worker (`QWEN_ASR_PYTHON`) |
| `srota` | Surajgameramp/srota (Qwen3-ASR-0.6B, Hinglish) | ASR | hi, hi-en | Worker (`QWEN_ASR_PYTHON`) |
| `omnilingual-asr` | Meta Omnilingual ASR (`omniASR_LLM_3B`) | ASR | hi, hi-en, sa | Worker (`OMNI_ASR_PYTHON`) |
| `indic-parler-tts` | ai4bharat/indic-parler-tts | TTS | hi, hi-en, sa | Worker (`PARLER_TTS_PYTHON`) |
| `indicf5-tts` | ai4bharat/IndicF5 with one fixed reference voice | TTS | hi, hi-en | Worker (`VOICE_CLONE_PYTHON`) |

Which model runs on which variety is set in `_SUPPORT` in `research.py`. Unsupported pairs are
reported in the results but never run.

## Why some models run in a worker

The app pins transformers 5.6.2 for Maya. qwen-asr, omnilingual-asr (fairseq2) and parler-tts each
need different transformers or torch versions. `model_worker.py` runs each of them in its own
virtual environment as a long-lived process. The app loads the model once in the timed "Load" step
and then sends it audio or text. Latency and RTF still leave out model loading, as for the other
models. If the variable for a worker is not set, the model runs inside the app process, which only
works if its packages are installed there.

## Setup (Linux GPU machine)

```bash
# Qwen3-ASR and Srota (shared environment)
uv venv --python 3.12 /opt/qwen-env
uv pip install --python /opt/qwen-env/bin/python -U qwen-asr soundfile
export QWEN_ASR_PYTHON=/opt/qwen-env/bin/python

# Omnilingual ASR (Linux only)
uv venv --python 3.12 /opt/omni-env
uv pip install --python /opt/omni-env/bin/python omnilingual-asr soundfile
export OMNI_ASR_PYTHON=/opt/omni-env/bin/python

# Indic Parler-TTS (gated: accept the terms on Hugging Face and set HF_TOKEN)
uv venv --python 3.11 /opt/parler-env
uv pip install --python /opt/parler-env/bin/python git+https://github.com/huggingface/parler-tts.git soundfile
export PARLER_TTS_PYTHON=/opt/parler-env/bin/python

# IndicF5 reuses the voice-cloning environment
bash setup_clone_env.sh /opt/clone-env
export VOICE_CLONE_PYTHON=/opt/clone-env/bin/python
export INDICF5_REF_WAV=/data/indicf5_ref.wav      # 6–12 s clean recording, one speaker
export INDICF5_REF_TEXT="...exact transcript of that recording..."

# IndicWhisper: no official Hugging Face repo. Download the Hindi and Sanskrit checkpoints from
# https://github.com/AI4Bharat/vistaar, unzip them, then:
export INDICWHISPER_HI_MODEL=/models/indicwhisper/hindi
export INDICWHISPER_SA_MODEL=/models/indicwhisper/sanskrit
```

## Optional settings

| Variable | Default |
|---|---|
| `TARA_MODEL_ID`, `TARA_REVISION` | `Trelis/tara`, unpinned |
| `QWEN3_ASR_MODEL_ID`, `QWEN3_ASR_REVISION` | `Qwen/Qwen3-ASR-1.7B`, unpinned |
| `SROTA_MODEL_ID`, `SROTA_REVISION` | `Surajgameramp/srota`, unpinned |
| `OMNI_ASR_MODEL_CARD` | `omniASR_LLM_3B` (use `omniASR_LLM_7B` on a GPU with 24 GB or more) |
| `PARLER_MODEL_ID`, `PARLER_REVISION` | `ai4bharat/indic-parler-tts`, unpinned |

**Before reported runs**, pin every revision (set the `*_REVISION` variables to a commit hash) and
record them in the paper.

## Things to check on the first run

- **Qwen3-ASR language name**: Hindi is sent as `"Hindi"` and code-mixed audio uses automatic
  detection (`QWEN_LANGUAGE` in `model_worker.py`). If qwen-asr rejects the name, change it there.
- **Omnilingual language codes**: `hin_Deva` and `san_Deva`. Confirm that both appear in
  `omnilingual_asr`'s `supported_langs` list.
- **Parler speakers**: Divya or Rohit for Hindi and Aryan for Sanskrit, taken from the model card's
  recommended speakers (`PARLER_SPEAKERS` in `model_worker.py`).
- **IndicWhisper Sanskrit**: the decoder is forced to `sa`. If the checkpoint has no language-token
  map, the app automatically retries without forcing a language.
