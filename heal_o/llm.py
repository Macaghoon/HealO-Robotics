"""
llm.py
Thin wrapper around the local Ollama server for generating Heal-O's
spoken responses.

Why local: no API key, no internet, no PII leaving the device. Quality
is "adequate for rephrasing already-safe content" rather than "top-tier
medical AI", so callers should ALWAYS validate output and fall back to
the pre-written safe scripts in burn_responses.py when validation fails
or the model is unreachable.

Uses urllib (stdlib) -- no `requests` dependency added.
"""

import json
import urllib.request
import urllib.error

from heal_o import config

OLLAMA_BASE = config.OLLAMA_BASE
DEFAULT_MODEL = config.OLLAMA_MODEL
DEFAULT_TIMEOUT = config.OLLAMA_TIMEOUT_SEC
DEFAULT_KEEP_ALIVE = config.OLLAMA_KEEP_ALIVE


def is_available(timeout=2):
    """Return True if the local Ollama server responds quickly."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/version",
                                    timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def generate(prompt, system=None, model=DEFAULT_MODEL,
             timeout=DEFAULT_TIMEOUT, temperature=0.5, max_tokens=200):
    """
    Send a prompt to Ollama and return the model's reply, or None on failure.

    No streaming -- blocks until the full response is generated.
    Failures (timeout, connection refused, bad JSON) return None so the
    caller can fall back to a safe static response.
    """
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": DEFAULT_KEEP_ALIVE,  # pin the model in RAM
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    if system:
        body["system"] = system
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read().decode("utf-8"))
            text = payload.get("response", "").strip()
            return text or None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        print(f"[llm] Ollama request failed: {e}")
        return None
    except Exception as e:
        print(f"[llm] Unexpected error: {e}")
        return None


def chat(messages, system=None, model=DEFAULT_MODEL,
         timeout=DEFAULT_TIMEOUT, temperature=0.5, max_tokens=200):
    """
    Multi-turn chat. `messages` is a list of {"role", "content"} dicts
    where role is "user" or "assistant". Returns the assistant's reply
    or None on failure.

    Uses Ollama's /api/chat endpoint so the model gets the full
    conversation history -- needed for follow-up questions to stay in
    context after the burn-check result.
    """
    body = {
        "model": model,
        "messages": list(messages),
        "stream": False,
        "keep_alive": DEFAULT_KEEP_ALIVE,  # pin the model in RAM
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    if system:
        body["messages"] = [{"role": "system", "content": system}] + body["messages"]
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read().decode("utf-8"))
            text = (payload.get("message") or {}).get("content", "").strip()
            return text or None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        print(f"[llm] Ollama chat failed: {e}")
        return None
    except Exception as e:
        print(f"[llm] Unexpected chat error: {e}")
        return None


def warm_up(model=DEFAULT_MODEL):
    """
    Trigger a tiny generation to load the model weights into RAM.

    The first call after Ollama starts can take 10+ extra seconds for an
    8B model to load. Calling this at app startup makes subsequent
    responses snappy during the demo.
    """
    print(f"[llm] Warming up {model} (one-time, takes a few seconds)...")
    reply = generate("Reply with the single word: ready", max_tokens=5,
                     temperature=0.0)
    if reply:
        print(f"[llm] Warm-up done: {reply.strip()!r}")
    else:
        print("[llm] Warm-up failed -- LLM responses will fall back to "
              "static scripts during the demo.")


if __name__ == "__main__":
    if not is_available():
        print("Ollama is not running.")
        print("Start it with: systemctl --user start ollama  "
              "(or: ollama serve in another terminal)")
        raise SystemExit(1)
    print(f"Ollama reachable at {OLLAMA_BASE}")
    reply = generate("Say 'hello' in one short, friendly sentence.")
    print(f"Reply: {reply!r}")
