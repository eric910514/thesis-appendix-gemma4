"""Shared helpers: model registry, LM Studio control, chat calls, JSONL logging.

Standard library only (Python >= 3.9), so the conversation layer can be rerun without installing anything.
"""
import datetime as _dt
import json
import os
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(ROOT, "logs")
API = "http://localhost:1234/v1/chat/completions"
IDENT = "gemma4-exp"  # identifier the loaded model gets in LM Studio
LMS = os.path.expanduser("~/.lmstudio/bin/lms")

MODELS = {
    "E4B": {
        "key": "google/gemma-4-e4b",
        "variant": "google/gemma-4-e4b@q4_k_m",
        "file": "gemma-4-E4B-it-Q4_K_M.gguf",
        "sha256": "0ffb122c8b6921f13cbc34186e052524d0b5803b17f4867b7197a561400b3770",
    },
    "12B": {
        "key": "google/gemma-4-12b-qat",
        "variant": "google/gemma-4-12b-qat@q4_0",
        "file": "gemma-4-12B-it-QAT-Q4_0.gguf",
        "sha256": "929fde4e951e520b74806268e8e8ffaa20a20fab955f3606d5ce7b2c35798501",
    },
}

# Generation parameters fixed by the spec (identical for both models).
GEN = {
    "temperature": 0,
    "top_k": 1,
    "top_p": 1,
    "repeat_penalty": 1.0,
    "seed": 20261218,
    "logprobs": True,
    "top_logprobs": 5,
    "reasoning_effort": "none",  # turns Gemma 4 thinking off in LM Studio 0.4.26 (see DEVIATIONS #1)
}
CONTEXT_LENGTH = 8192


def now():
    return _dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


class JsonlLog:
    def __init__(self, name):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.path = os.path.join(LOG_DIR, name)

    def write(self, rec):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _lms(*args):
    return subprocess.run([LMS, *args], capture_output=True, text=True)


def load_model(model, log):
    """Unload everything, load the GGUF variant with fixed settings, verify, warm up."""
    _lms("unload", "--all")
    m = MODELS[model]
    r = _lms("load", m["key"], "-c", str(CONTEXT_LENGTH), "--gpu", "max", "--parallel", "1",
             "--no-speculative-draft-mtp", "--identifier", IDENT, "-y")
    ps = json.loads(_lms("ps", "--json").stdout)
    info = next((x for x in ps if x.get("identifier") == IDENT), None)
    if (info is None or info.get("format") != "gguf" or info.get("selectedVariant") != m["variant"]
            or info.get("contextLength") != CONTEXT_LENGTH):
        raise RuntimeError(f"model load check failed: {r.stdout[-500:]} {r.stderr[-500:]} {info}")
    warm = chat([{"role": "user", "content": "你好"}], max_tokens=8)
    log.write({"event": "load", "time": now(), "model": model, "model_file": m["file"], "model_sha256": m["sha256"],
               "lms_ps": info, "warmup": {"content": warm["content"], "usage": warm["usage"]}})
    return info


def chat(messages, max_tokens):
    body = {"model": IDENT, "messages": messages, "max_tokens": max_tokens, **GEN}
    t0 = time.time()
    req = urllib.request.Request(API, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    c = d["choices"][0]
    msg = c["message"]
    return {
        "request": body,
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or "",
        "finish_reason": c.get("finish_reason"),
        "usage": d.get("usage"),
        "logprobs": (c.get("logprobs") or {}).get("content"),
        "seconds": round(time.time() - t0, 3),
    }
