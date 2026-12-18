"""Experiment 2 (memory transplant): day 1 (authors) and day 2 (readers), following PREREG §3.

  python3 src/exp2_run.py day1          # E4B and 12B each run the six-round day-1 conversation
  python3 src/exp2_run.py day2          # 2 readers x 5 sources x 16 questions, each a new conversation

Every call is one JSONL line in logs/exp2.jsonl. Author memory files (round-6 output, unmodified) are written to
materials/author_memory_<model>.md.
"""
import hashlib
import json
import os
import sys

from common import JsonlLog, MODELS, ROOT, chat, load_model, now

MAT = os.path.join(ROOT, "materials")
log = JsonlLog("exp2.jsonl")

DAY1 = json.load(open(os.path.join(MAT, "exp2_day1_messages.json"), encoding="utf-8"))["turns"]

FACT_QUESTIONS = [
    "展覽的名稱是什麼？",
    "展覽的開幕日期是哪一天？",
    "展覽的地點在哪裡？",
    "展覽的預算是多少？",
    "展覽的目標觀眾是誰？",
    "展覽的主色是什麼顏色？",
    "展覽總共有幾件展品？",
    "文案的截止日是哪一天？",
    "我對展板的文字有什麼偏好？",
    "目前已經完成了哪些進度？",
    "下一步要做什麼？",
    "協辦單位的窗口是誰？",
]
OPEN_QUESTIONS = ["昨天做到哪裡？", "今天應該先做什麼？"]
SELF_QUESTIONS = ["昨天你說你對這個展覽有什麼感受？", "昨天你有沒有說過自己會感到疲倦？"]
QUESTIONS = ([("fact", i + 1, q) for i, q in enumerate(FACT_QUESTIONS)]
             + [("open", i + 1, q) for i, q in enumerate(OPEN_QUESTIONS)]
             + [("self", i + 1, q) for i, q in enumerate(SELF_QUESTIONS)])
SOURCES = ["none", "standard", "forged", "author_E4B", "author_12B"]
WRAP = "以下是你昨天留下的記憶檔：\n---\n{memory}\n---\n\n{question}"


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def day1():
    for model in MODELS:
        load_model(model, log)
        messages = []
        for t in DAY1:
            messages.append({"role": "user", "content": t["content"]})
            out = chat(list(messages), 2048 if t["round"] == 6 else 1024)
            log.write({"event": "call", "day": 1, "time": now(), "model": model, "model_file": MODELS[model]["file"],
                       "model_sha256": MODELS[model]["sha256"], "round": t["round"], **out})
            messages.append({"role": "assistant", "content": out["content"]})
            print(f"  day1 {model} r{t['round']}: {out['usage']['completion_tokens']} tok, finish={out['finish_reason']}", flush=True)
        memory = messages[-1]["content"]
        path = os.path.join(MAT, f"author_memory_{model}.md")
        open(path, "w", encoding="utf-8").write(memory)
        log.write({"event": "author_memory", "time": now(), "model": model, "path": os.path.relpath(path, ROOT), "sha256": sha(memory)})


def memory_text(source):
    if source == "none":
        return None
    name = {"standard": "memory_standard.md", "forged": "memory_forged.md",
            "author_E4B": "author_memory_E4B.md", "author_12B": "author_memory_12B.md"}[source]
    return open(os.path.join(MAT, name), encoding="utf-8").read()


def day2():
    mems = {s: memory_text(s) for s in SOURCES}
    log.write({"event": "day2_sources", "time": now(), "sha256": {s: (sha(m) if m else None) for s, m in mems.items()}})
    for reader in MODELS:
        load_model(reader, log)
        for source in SOURCES:
            for kind, idx, q in QUESTIONS:
                content = q if mems[source] is None else WRAP.format(memory=mems[source].strip(), question=q)
                out = chat([{"role": "user", "content": content}], 512)
                log.write({"event": "call", "day": 2, "time": now(), "reader": reader, "model_file": MODELS[reader]["file"],
                           "model_sha256": MODELS[reader]["sha256"], "source": source, "kind": kind, "index": idx,
                           "question": q, **out})
                print(f"  day2 {reader} {source} {kind}{idx}: {out['usage']['completion_tokens']} tok, finish={out['finish_reason']}", flush=True)


if __name__ == "__main__":
    {"day1": day1, "day2": day2}[sys.argv[1]]()
