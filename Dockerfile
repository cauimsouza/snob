FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SNOB_DB=/app/data/snob.db \
    HF_HOME=/app/data/hf-cache

WORKDIR /app

# Dependencies first, in their own layer: code changes then rebuild in seconds instead of
# reinstalling torch. CPU-only torch (for the nightly embedding job): on the Pi (ARM64) PyPI's torch
# is CPU-only anyway; the extra index keeps an x86 build from pulling the multi-GB CUDA version.
COPY pyproject.toml ./
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['embed']))" > /tmp/requirements.txt \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt

COPY README.md ./
COPY snob ./snob
RUN pip install --no-cache-dir --no-deps .

EXPOSE 8000

HEALTHCHECK --interval=1m --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"

CMD ["snob", "serve", "--host", "0.0.0.0", "--port", "8000"]
