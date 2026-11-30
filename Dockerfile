FROM condaforge/miniforge3:24.11.3-0

ENV PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    USE_TF=0 \
    USE_FLAX=0 \
    TRANSFORMERS_NO_TF=1 \
    MFA_ROOT_DIR=/home/appuser/.local/share/MFA \
    TRITON_CACHE_DIR=/home/appuser/.cache/triton \
    NATURALNESS_ROOT=/data/naturalness \
    PATH=/opt/mfa/bin:/opt/app-env/bin:${PATH}

WORKDIR /app

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    cmake \
    build-essential \
    protobuf-compiler \
    ffmpeg \
    libsndfile1 \
    # Spaces Dev Mode needs bash, curl, wget, procps, git and git-lfs; tmux keeps long benchmark
    # runs alive when the SSH connection drops (BENCHMARK.md).
    curl \
    wget \
    procps \
    git-lfs \
    tmux \
    && rm -rf /var/lib/apt/lists/*

RUN mamba create -y -p /opt/mfa -c conda-forge python=3.11 montreal-forced-aligner \
    && mamba create -y -p /opt/app-env -c conda-forge python=3.11 pip \
    && mamba clean -afy

COPY requirements.txt ./
RUN /opt/app-env/bin/pip install --no-cache-dir -r requirements.txt

COPY app.py research.py speech_core.py batch_research.py deepfake.py textnorm.py stats.py \
     naturalness.py naturalness_cli.py naturalness_ui.py voice_clone.py mms_finetune.py model_worker.py indicwhisper.py \
     prepare_datasets.py run_benchmark.py ./
COPY Hindi_Dict_g2g.txt Hindi_All_Acoustic.zip Sanskrit_Dict.txt Sanskrit_Acoustic_Model.zip ./
COPY .streamlit ./.streamlit

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /home/appuser/.local/share/MFA /home/appuser/.cache/triton /data/naturalness \
       /opt/clone-env /opt/clone-setup /opt/qwen-env /opt/omni-env /opt/parler-env \
    && chown -R appuser:appuser /app /home/appuser/.local /home/appuser/.cache /data \
       /opt/clone-env /opt/clone-setup /opt/qwen-env /opt/omni-env /opt/parler-env

USER appuser
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
# The voice-clone environment and the worker environments for models whose packages conflict with
# the app (see MODELS.md). They all use the same torch 2.8.0 / CUDA 12.8 wheels (~5 GB with the
# NVIDIA libraries). They are built in ONE step from one shared uv cache with hardlinks, so the
# image stores those files once instead of once per environment; the cache is deleted in the same
# step. Separate steps would store a full copy per environment, and the much larger image ran
# the Space builder out of memory while pushing (OOMKilled).
# Leave a name out of WORKER_ENVS to skip it, e.g. --build-arg WORKER_ENVS="qwen parler". A skipped
# model then fails with a clear "points to ..., which does not exist" message.
ARG WORKER_ENVS="qwen omni parler"
COPY requirements-clone.txt setup_clone_env.sh requirements-qwen.txt requirements-omni.txt \
     requirements-parler.txt setup_worker_env.sh /opt/clone-setup/
RUN export UV_CACHE_DIR=/opt/clone-setup/uv-cache UV_LINK_MODE=hardlink \
    && bash /opt/clone-setup/setup_clone_env.sh /opt/clone-env \
    && for name in qwen omni parler; do \
         case " $WORKER_ENVS " in *" $name "*) bash /opt/clone-setup/setup_worker_env.sh "$name" "/opt/$name-env" ;; esac; \
       done \
    && rm -rf /opt/clone-setup/uv-cache
ENV VOICE_CLONE_PYTHON=/opt/clone-env/bin/python \
    QWEN_ASR_PYTHON=/opt/qwen-env/bin/python \
    OMNI_ASR_PYTHON=/opt/omni-env/bin/python \
    PARLER_TTS_PYTHON=/opt/parler-env/bin/python

ENV TORCH_HOME=/home/appuser/.cache/torch
RUN /opt/app-env/bin/python -c "import torch; torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True)"

RUN /opt/mfa/bin/mfa server init

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true"]
