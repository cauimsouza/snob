FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SNOB_DB=/app/data/snob.db \
    HF_HOME=/app/data/hf-cache

WORKDIR /app

COPY pyproject.toml README.md ./
COPY snob ./snob
# CPU-only torch (for the nightly embedding job). On the Pi (ARM64) PyPI's torch is CPU-only anyway;
# the extra index keeps an x86 build from pulling the multi-GB CUDA version.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu '.[embed]'

EXPOSE 8000

HEALTHCHECK --interval=1m --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"

CMD ["snob", "serve", "--host", "0.0.0.0", "--port", "8000"]
