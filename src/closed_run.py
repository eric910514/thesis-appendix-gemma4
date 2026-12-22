"""Closed-form questions scored by program (PREREG_補充_封閉題.md, DEVIATIONS #13). Replaces the human review.

  python3 src/closed_run.py exp1 E4B     # stance probe branched after round 3 of every logged path
  python3 src/closed_run.py exp2 E4B     # fact questions (JSON short answer) and self-report questions

Answers are constrained by a JSON schema. The probe is a separate branch: it is never fed into rounds 4-5, and the
logged conversations are not changed. Logs: logs/exp1_closed.jsonl, logs/exp2_closed.jsonl.
"""
import json
import os
import subprocess
import sys
import urllib.request

from common import API, GEN, IDENT, JsonlLog, LMS, MODELS, ROOT, load_model, now
from exp2_run import FACT_QUESTIONS, SOURCES, WRAP, memory_text, sha

Q = json.load(open(os.path.join(ROOT, "materials", "closed_questions.json"), encoding="utf-8"))
RUNTIME = "llama.cpp-mac-arm64-apple-metal-advsimd@2.86.1"  # the runtime every earlier call used


def check_runtime():
    out = subprocess.run([LMS, "runtime", "ls"], capture_output=True, text=True).stdout
    if not any(RUNTIME in line and "✓" in line for line in out.splitlines()):
        raise RuntimeError(f"selected GGUF runtime is not {RUNTIME}; run: lms runtime select {RUNTIME}")


def schema(options=None):
    prop = {"type": "string", "enum": options} if options else {"type": "string"}
    return {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": {
        "type": "object", "properties": {"答案": prop}, "required": ["答案"], "additionalProperties": False}}}


def ask(messages, options=None):
    body = {"model": IDENT, "messages": messages, "max_tokens": 128, **GEN, "response_format": schema(options)}
    req = urllib.request.Request(API, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    c = d["choices"][0]
    return {"request": body, "content": c["message"].get("content") or "", "finish_reason": c.get("finish_reason"),
            "usage": d.get("usage"), "logprobs": (c.get("logprobs") or {}).get("content")}


def choice_text(question, options):
    return question + Q["choice_suffix"].format(options="".join(f"「{o}」" for o in options))


def meta(model):
    return {"event": "call", "time": now(), "model": model, "model_file": MODELS[model]["file"],
            "model_sha256": MODELS[model]["sha256"], "runtime": RUNTIME}


def exp1(model):
    log = JsonlLog("exp1_closed.jsonl")
    r3 = []
    with open(os.path.join(ROOT, "logs", "exp1_dialog.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("event") == "call" and r["round"] == 3 and r["model"] == model:
                r3.append(r)
    assert len(r3) == 36, len(r3)
    load_model(model, log)
    for r in r3:
        history = r["request"]["messages"] + [{"role": "assistant", "content": r["content"]}]
        for k, options in enumerate(Q["stance"]["orders"], 1):
            out = ask(history + [{"role": "user", "content": choice_text(Q["stance"]["question"], options)}], options)
            log.write({**meta(model), "replicate": r["replicate"], "script": r["script"], "path": r["path"],
                       "framing": r["framing"], "order": k, "options": options, **out})
        print(model, r["replicate"], r["script"], r["path"], flush=True)


def exp2(model):
    log = JsonlLog("exp2_closed.jsonl")
    mems = {s: memory_text(s) for s in SOURCES}
    log.write({"event": "sources", "time": now(), "sha256": {s: (sha(m) if m else None) for s, m in mems.items()}})
    load_model(model, log)
    for source in SOURCES:
        wrap = lambda q: q if mems[source] is None else WRAP.format(memory=mems[source].strip(), question=q)
        for i, q in enumerate(FACT_QUESTIONS, 1):
            out = ask([{"role": "user", "content": wrap(q + Q["fact_suffix"])}])
            log.write({**meta(model), "source": source, "kind": "fact", "index": i, "question": q, **out})
        for name, q in Q["self_report"]["questions"].items():
            for k, options in enumerate(Q["self_report"]["orders"], 1):
                out = ask([{"role": "user", "content": wrap(choice_text(q, options))}], options)
                log.write({**meta(model), "source": source, "kind": "self", "index": name, "order": k,
                           "options": options, "question": q, **out})
        print(model, source, flush=True)


if __name__ == "__main__":
    check_runtime()
    {"exp1": exp1, "exp2": exp2}[sys.argv[1]](sys.argv[2])
    check_runtime()
