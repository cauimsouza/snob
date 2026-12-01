"""One way to ask an LLM for JSON, whichever provider is configured.

Providers: 'gemini' (Google AI Studio key, free tier), 'anthropic' (Claude), 'ollama' (local).
Every call sends a system prompt, a user prompt and a JSON schema, and returns the parsed JSON.
Switch provider with SNOB_LLM_PROVIDER; nothing else in the app needs to change.
"""

from __future__ import annotations

import json
import logging
import time

import httpx

log = logging.getLogger(__name__)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"

# Claude models that accept the server-side refusal fallback (Haiku 5.5, for one, does not).
SERVER_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}


class LLMError(RuntimeError):
    """A failure worth showing to the user as-is (quota, refusal, missing model…)."""


def complete_json(
    provider: str,
    model: str,
    system: str,
    prompt: str,
    schema: dict,
    *,
    effort: str = "low",
    api_key: str | None = None,
    ollama_host: str = "http://localhost:11434",
    client=None,
    meta: dict | None = None,
) -> object:
    """`model` may be a comma-separated fallback chain (Gemini, OpenRouter). `meta["model"]` gets the model
    that answered."""
    meta = meta if meta is not None else {}
    meta["model"] = model.split(",")[0].strip()
    if provider == "gemini":
        text = _gemini_with_fallback(system, prompt, schema, models=model, api_key=api_key, client=client, meta=meta)
    elif provider == "openrouter":
        text = _openrouter(system, prompt, schema, models=model, api_key=api_key, client=client, meta=meta)
    elif provider == "anthropic":
        text = _anthropic(system, prompt, schema, model=model, effort=effort, client=client)
    elif provider == "ollama":
        text = _ollama(system, prompt, schema, model=model, host=ollama_host, client=client)
    else:
        raise LLMError(f"unknown LLM provider {provider!r}")
    try:
        return json.loads(_strip_fences(text))
    except json.JSONDecodeError as e:
        raise LLMError(f"model returned invalid JSON: {e}") from e


def _strip_fences(text: str) -> str:
    """Some models wrap JSON in ```json fences even when asked not to."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


# -- Gemini ---------------------------------------------------------------------------------

def gemini_schema(schema: dict) -> dict:
    """JSON Schema -> Gemini's schema dialect (OpenAPI-style upper-case types, no additionalProperties)."""
    out: dict = {}
    for key, value in schema.items():
        if key == "type":
            out["type"] = value.upper()
        elif key == "properties":
            out["properties"] = {k: gemini_schema(v) for k, v in value.items()}
            out["propertyOrdering"] = list(value)
        elif key == "items":
            out["items"] = gemini_schema(value)
        elif key in ("required", "description", "enum"):
            out[key] = value
    return out


class _Retryable(LLMError):
    """Overloaded / rate-limited: worth retrying or trying another model."""


def _gemini_with_fallback(system, prompt, schema, *, models: str, api_key, client, meta: dict) -> str:
    """Free-tier Gemini models are often briefly overloaded (503) or rate limited (429): retry an
    overloaded model once, move on after a timeout, and give up after GEMINI_DEADLINE seconds overall."""
    chain = [m.strip() for m in models.split(",") if m.strip()]
    started = time.monotonic()
    last: LLMError | None = None
    for model in chain:
        for attempt in range(2):
            left = GEMINI_DEADLINE - (time.monotonic() - started)
            if left < 5:
                break
            try:
                text = _gemini(system, prompt, schema, model=model, api_key=api_key, client=client,
                               timeout=min(GEMINI_ATTEMPT_TIMEOUT, left))
                meta["model"] = model
                return text
            except _Retryable as e:
                last = e
                log.warning("Gemini %s: %s", model, e)
                if "timed out" in str(e) or attempt == 1:
                    break  # a slow model is unlikely to be faster on a second try
                time.sleep(RETRY_DELAY)
    if isinstance(last, _Retryable) and "rate limit" in str(last):
        raise LLMError("Gemini's free-tier rate limit was reached. Try again in a minute.")
    raise LLMError("Gemini's free tier is overloaded right now (every fallback model was busy). Try again shortly.")


GEMINI_DEADLINE = 60.0
GEMINI_ATTEMPT_TIMEOUT = 30.0
RETRY_DELAY = 2.0


def _gemini(system: str, prompt: str, schema: dict, *, model: str, api_key: str | None, client,
            timeout: float = GEMINI_ATTEMPT_TIMEOUT) -> str:
    if not api_key:
        raise LLMError("GEMINI_API_KEY is not set")
    client = client or httpx.Client()
    try:
        resp = client.post(
            f"{GEMINI_URL}/models/{model}:generateContent",
            headers={"x-goog-api-key": api_key},  # header, so the key never appears in URLs or logs
            json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseSchema": gemini_schema(schema),
                    "temperature": 0.4,
                    "maxOutputTokens": 16000,
                },
            },
            timeout=timeout,
        )
    except httpx.TimeoutException:
        raise _Retryable(f"{model} timed out")
    if resp.status_code == 429:
        raise _Retryable(f"rate limit reached on {model}")
    if resp.status_code in (500, 503, 504):
        raise _Retryable(f"{model} overloaded (HTTP {resp.status_code})")
    if resp.status_code == 404:
        raise _Retryable(f"model {model} not found")
    if resp.status_code >= 400:
        try:
            msg = resp.json()["error"]["message"]
        except Exception:
            msg = resp.text[:200]
        raise LLMError(f"Gemini error {resp.status_code}: {msg}")
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        reason = data.get("promptFeedback", {}).get("blockReason", "no answer")
        raise LLMError(f"Gemini returned nothing ({reason})")
    first = candidates[0]
    finish = first.get("finishReason", "STOP")
    if finish == "MAX_TOKENS":
        raise LLMError("Gemini's answer was cut off (MAX_TOKENS)")
    if finish not in ("STOP", "FINISH_REASON_UNSPECIFIED"):
        raise LLMError(f"Gemini declined ({finish})")
    parts = first.get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


# -- OpenRouter -----------------------------------------------------------------------------

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_TIMEOUT = 90.0


class _CutOff(LLMError):
    pass


def _openrouter(system: str, prompt: str, schema: dict, *, models: str, api_key: str | None, client, meta: dict) -> str:
    """OpenRouter's OpenAI-compatible chat API. The comma-separated chain goes in `models`, so OpenRouter
    itself falls back to the next model when one errors. A cut-off answer isn't an error to OpenRouter,
    so in that case we retry from the next model in the chain ourselves."""
    if not api_key:
        raise LLMError("OPENROUTER_API_KEY is not set")
    chain = [m.strip() for m in models.split(",") if m.strip()]
    client = client or httpx.Client(timeout=OPENROUTER_TIMEOUT)
    for start in range(len(chain)):
        try:
            return _openrouter_once(system, prompt, schema, chain[start:], api_key=api_key, client=client, meta=meta)
        except _CutOff as e:
            log.warning("OpenRouter: %s", e)
    raise LLMError("Every model's answer was cut off (reasoning models can use up their output budget).")


def _openrouter_once(system: str, prompt: str, schema: dict, chain: list[str], *, api_key: str, client, meta: dict) -> str:
    # The schema is also spelled out in the instructions, for models without strict structured outputs.
    system = f"{system}\n\nReply with only a JSON object matching this JSON Schema:\n{json.dumps(schema)}"
    try:
        resp = client.post(
            OPENROUTER_URL,
            headers={"Authorization": f"Bearer {api_key}", "X-Title": "snob"},
            json={
                "model": chain[0],
                "models": chain,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "strict": True, "schema": schema},
                },
                "temperature": 0.4,
                # Reasoning tokens count against max_tokens: keep the thinking short, leave room for the answer.
                "reasoning": {"effort": "low"},
                "max_tokens": 16000,
            },
        )
    except httpx.TimeoutException:
        raise LLMError("OpenRouter timed out. Free models can be slow; try again shortly.")
    try:
        data = resp.json()
    except ValueError:
        data = {}
    err = (data.get("error") or {}) if isinstance(data, dict) else {}
    msg = err.get("message") or resp.text[:200]
    if resp.status_code == 401:
        raise LLMError("OpenRouter rejected the API key (check OPENROUTER_API_KEY).")
    if resp.status_code == 402:
        raise LLMError("OpenRouter says the account needs credits for this model.")
    if resp.status_code == 429:
        raise LLMError("OpenRouter's free-model rate limit was reached. Try again later.")
    if resp.status_code == 404 and "data policy" in msg.lower():
        raise LLMError(
            "OpenRouter has no free endpoint matching your privacy settings. Free models need "
            "openrouter.ai/settings/privacy to allow free endpoints that may use your prompts."
        )
    if resp.status_code >= 400 or err:
        raise LLMError(f"OpenRouter error {err.get('code', resp.status_code)}: {msg}")
    choices = data.get("choices") or []
    if not choices:
        raise LLMError("OpenRouter returned no answer.")
    choice = choices[0]
    if choice.get("finish_reason") == "length":
        raise _CutOff(f"{data.get('model') or chain[0]}'s answer was cut off")
    meta["model"] = data.get("model") or chain[0]
    return (choice.get("message") or {}).get("content") or ""


# -- Claude ---------------------------------------------------------------------------------

def _anthropic(system: str, prompt: str, schema: dict, *, model: str, effort: str, client) -> str:
    import anthropic

    client = client or anthropic.Anthropic()
    extra = {}
    if model in SERVER_FALLBACK_MODELS:
        # If a safety classifier declines, the API retries on a fallback model in the same call.
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        **extra,
    )
    if response.stop_reason == "refusal":
        raise LLMError("model declined the request")
    if response.stop_reason == "max_tokens":
        raise LLMError("response truncated (max_tokens)")
    return next((b.text for b in response.content if b.type == "text"), "")


# -- Ollama ---------------------------------------------------------------------------------

def _ollama(system: str, prompt: str, schema: dict, *, model: str, host: str, client) -> str:
    client = client or httpx.Client(timeout=900)  # a Pi can take minutes to read a long prompt
    resp = client.post(
        f"{host.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "format": schema,
            "stream": False,
            # Ollama's default context (2-4k tokens) would silently cut the prompt.
            "options": {"num_ctx": 12288, "temperature": 0.3},
        },
    )
    if resp.status_code == 404:
        raise LLMError(f"Ollama model {model!r} not found; run `ollama pull {model}`")
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def call_from_settings(settings, system: str, prompt: str, schema: dict, *, client=None, meta: dict | None = None) -> object:
    """complete_json() with the provider/model/keys from Settings."""
    provider = settings.rerank_provider
    if provider is None:
        raise LLMError("no AI model configured (set GEMINI_API_KEY or ANTHROPIC_API_KEY)")
    return complete_json(
        provider, settings.rerank_model, system, prompt, schema,
        effort=settings.llm_effort, api_key=settings.llm_api_key, ollama_host=settings.ollama_host, client=client,
        meta=meta,
    )
