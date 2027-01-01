FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 RAG_MODEL_CACHE=/models
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --system --uid 10001 app
# The two search models are part of the image, so a start needs no download.
RUN python -c "from agentic_rag.config import Settings as S; from agentic_rag.models import *; \
f = S.model_fields; LocalEmbedder(f['embedding_model'].default, '/models'); LocalReranker(f['rerank_model'].default, '/models')" \
 && chown -R app /models
COPY demo ./demo
USER app
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=4s --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"
CMD ["rag", "serve", "--host", "0.0.0.0"]
