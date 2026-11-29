# The web chat as a container image. LEARNING.md (step 4) explains each part.
#
#   docker compose up --build --wait   # the chat and a Qdrant server (compose.yaml)
#   docker build -t rag-assistant .    # the image on its own
#
# Two stages. The first builds the project's wheel and downloads a wheel for each
# dependency. The second installs those wheels and nothing else, so the image has
# no build tools, no source tree and no pip cache in it.
#
# The base image is pinned by its digest as well as its tag. A tag can be moved to
# other content; a digest can't. Dependabot updates both (.github/dependabot.yml).

FROM python:3.13.18-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# The project's own wheel, plus one for every package it needs, all in /wheels.
RUN python -m pip wheel --wheel-dir /wheels ".[web]"


FROM python:3.13.18-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

LABEL org.opencontainers.image.title="rag-assistant" \
      org.opencontainers.image.description="Agentic RAG knowledge assistant: grounded answers with citations over your own documents" \
      org.opencontainers.image.source="https://github.com/MITRAKER/agentic-rag-assistant" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore

# Install from the first stage's wheels only. --no-index keeps pip off the internet,
# so a package on PyPI that happens to share a name can never be picked instead.
# The wheels are mounted for this one command rather than copied, so they don't
# stay in the image. (DL3013 asks for pinned versions: the wheels are the pins.)
# hadolint ignore=DL3013
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    python -m pip install --no-index --find-links=/wheels "rag-assistant[web]"

# The app runs as an ordinary user, never as root. The folders that will hold
# volumes are created here, owned by that user: an empty named volume takes the
# owner of the folder it's mounted on.
RUN groupadd --gid 10001 rag \
    && useradd --no-log-init --create-home --uid 10001 --gid 10001 rag \
    && install -d -o rag -g rag /home/rag/models /home/rag/qdrant_data

# FASTEMBED_CACHE_PATH: the embedding and reranking models are downloaded here on
# the first start. Keep it on a volume and they are downloaded only once.
# HF_HOME: Hugging Face's own cache goes on the same volume.
# RAG_QDRANT_PATH: the embedded database, used when RAG_QDRANT_URL isn't set.
ENV HOME=/home/rag \
    FASTEMBED_CACHE_PATH=/home/rag/models \
    HF_HOME=/home/rag/models/huggingface \
    RAG_QDRANT_PATH=/home/rag/qdrant_data

WORKDIR /home/rag
USER 10001:10001
EXPOSE 8000

# Docker asks /healthz every 30 seconds and marks the container unhealthy after
# three failures. The first start downloads about 210 MB of models, so failures
# don't count for the first five minutes. The ProxyHandler({}) makes sure a proxy
# setting in the environment can't send this local request elsewhere.
HEALTHCHECK --interval=30s --timeout=5s --start-period=5m --start-interval=2s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.build_opener(u.ProxyHandler({})).open('http://127.0.0.1:8000/healthz', timeout=4)"]

# 0.0.0.0: listen on every interface of the container, or the published port
# can't reach the server. Which machines can reach that port is decided when it's
# published (compose.yaml publishes it on 127.0.0.1 only).
CMD ["rag", "serve", "--host", "0.0.0.0", "--port", "8000"]
