#!/usr/bin/env bash
# Build one model_worker.py environment and print the variable to set.
#   bash setup_worker_env.sh qwen|omni|parler [target_dir]      (default /opt/<name>-env; needs network)
set -euo pipefail
NAME="${1:?usage: setup_worker_env.sh qwen|omni|parler [target_dir]}"
TARGET="${2:-/opt/${NAME}-env}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$NAME" in
  qwen)   PY=3.12; VAR=QWEN_ASR_PYTHON;   CHECK="import qwen_asr" ;;
  omni)   PY=3.11; VAR=OMNI_ASR_PYTHON;   CHECK="from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline" ;;
  # The checks import what the model load needs, so a broken environment fails the build, not the app.
  parler) PY=3.11; VAR=PARLER_TTS_PYTHON; CHECK="import parler_tts; from sentencepiece import sentencepiece_model_pb2; from transformers import AutoTokenizer" ;;
  *) echo "unknown worker environment: $NAME (use qwen, omni or parler)" >&2; exit 2 ;;
esac
command -v uv >/dev/null 2>&1 || pip install --no-cache-dir uv
uv venv --python "$PY" "$TARGET"
# No --no-cache: the Dockerfile shares one uv cache (UV_LINK_MODE=hardlink) across all environments,
# so identical files such as torch and the CUDA libraries are stored once. Set UV_NO_CACHE=1 to opt out.
uv pip install --python "$TARGET/bin/python" -r "$HERE/requirements-${NAME}.txt"
"$TARGET/bin/python" -c "$CHECK; import soundfile, torch; print('$NAME env OK | torch', torch.__version__, '| CUDA build', torch.version.cuda)"
echo "export $VAR=$TARGET/bin/python"
