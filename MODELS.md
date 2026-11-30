# Added ASR and TTS models

| Key | Model | Type | Varieties run | How it runs |
|---|---|---|---|---|
| `indicwhisper-hi` | AI4Bharat IndicWhisper, Hindi checkpoint | ASR | hi, hi-en | In the app (transformers) |
| `indicwhisper-sa` | AI4Bharat IndicWhisper, Sanskrit checkpoint | ASR | sa | In the app (transformers) |
| `tara` | Trelis/tara (Whisper large-v3, Hinglish) | ASR | hi, hi-en | In the app (transformers) |
| `qwen3-asr` | Qwen/Qwen3-ASR-1.7B | ASR | hi, hi-en | Worker (`QWEN_ASR_PYTHON`) |
| `srota` | Surajgameramp/srota (Qwen3-ASR-0.6B, Hinglish) | ASR | hi, hi-en | Worker (`QWEN_ASR_PYTHON`) |
| `omnilingual-asr` | Meta Omnilingual ASR (`omniASR_LLM_3B`; `omniASR_LLM_1B` on T4) | ASR | hi, hi-en, sa | Worker (`OMNI_ASR_PYTHON`) |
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

## Docker image and Hugging Face Space

The Dockerfile builds all three worker environments and sets their variables. They and the
voice-clone environment use the same torch 2.8 / CUDA 12.8 wheels. They are built in one step from a
shared uv cache with hardlinks, so the image stores torch and the NVIDIA libraries (~5 GB) once
rather than once per environment. Each extra environment then adds about 1–2 GB of its own packages.
Built separately, the image was large enough to run the Space builder out of memory (OOMKilled)
while pushing. To skip an environment, leave it out of the build argument:

```bash
docker build --build-arg WORKER_ENVS="qwen parler" -t hindi-asr-tts .   # no Omnilingual
```

On a Space, set `WORKER_ENVS` as a build variable in the Space settings. Set the secrets `HF_TOKEN`
(Indic Parler-TTS and IndicF5 are gated), `INDICF5_REF_WAV` and `INDICF5_REF_TEXT`.
IndicWhisper still needs its checkpoint folders: put them on the `/data` volume and set
`INDICWHISPER_HI_MODEL` and `INDICWHISPER_SA_MODEL` to those folders.

## Setup (Linux GPU machine without Docker)

The pinned packages are in `requirements-qwen.txt`, `requirements-omni.txt` and
`requirements-parler.txt` (resolved for Linux x86_64 on 2026-11-28).

```bash
bash setup_worker_env.sh qwen      # Qwen3-ASR and Srota   -> prints export QWEN_ASR_PYTHON=...
bash setup_worker_env.sh omni      # Omnilingual ASR       -> prints export OMNI_ASR_PYTHON=...
bash setup_worker_env.sh parler    # Indic Parler-TTS      -> prints export PARLER_TTS_PYTHON=...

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
| `OMNI_ASR_MODEL_CARD` | chosen from the GPU: `omniASR_LLM_3B` where bfloat16 works (L4, A10, A100), `omniASR_LLM_1B` on GPUs without it (T4), because 3B in float32 does not fit beside other models on 16 GB. Set it to force a size, e.g. `omniASR_LLM_7B` on 24 GB or more. The app log line "Worker omnilingual-asr loaded: …" says which one ran; report it in the paper. |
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
