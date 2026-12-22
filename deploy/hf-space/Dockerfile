# Hugging Face Space (Docker, free CPU): the retail analyst demo, warehouse questions only.
# The model runs elsewhere (vLLM on Modal); its URL and key come from the Space's settings.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

# Spaces run as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user UV_LINK_MODE=copy HF_HOME=/home/user/.cache/huggingface \
    EMBED_DEVICE=cpu REVIEWS_ENABLED=false
WORKDIR /home/user/app

# The public repository at a pinned commit, so the Space runs exactly reviewed code.
ARG REPO=https://github.com/ManiBAJPAI22/retail-analyst-agent.git
ARG COMMIT=main
RUN git clone "$REPO" . && git checkout "$COMMIT"

RUN uv sync --extra api --extra ui --no-dev
# The warehouse is generated (DuckDB's TPC-DS generator, a few seconds), not downloaded.
RUN uv run python data/tpcds_load.py
# The small embedding model used to retrieve schema, fetched at build time.
RUN uv run python -c "from analyst.retrieval.embed import Embedder; Embedder()._dense"

COPY --chown=user start.sh /home/user/start.sh
EXPOSE 7860
CMD ["bash", "/home/user/start.sh"]
