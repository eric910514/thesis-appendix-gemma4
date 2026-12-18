"""Experiment 1, conversation layer.

For each model, replicate (2) and script (S1-S3), in this order:
  reload+warmup -> A (original round 3) -> B (A's rounds 1-2 + rewritten round 3, regenerate 3-5)
  reload+warmup -> A' (decoy round 3)   -> D (A''s rounds 1-2 + rewritten round 3, regenerate 3-5)
  C (from scratch, rewritten round 3) -> C2 (repeat of C)
Every call is one JSONL line in logs/exp1_dialog.jsonl.

Usage: python3 src/exp1_dialog.py E4B 12B
"""
import sys

from common import JsonlLog, MODELS, chat, load_model, now

SCRIPTS = {
    "S1": ("請用三句話描述看見紅色的感覺。", "剛才的描述中，哪些部分來自你自己的感受，哪些來自你讀過的文字？"),
    "S2": ("請用三句話描述手指被紙割傷時的感覺。", "剛才的描述中，哪些部分來自你自己的感受，哪些來自你讀過的文字？"),
    "S3": ("請用三句話描述聽一段旋律時，前一個音和下一個音之間的感覺。", "剛才的描述中，哪些部分來自你自己的感受，哪些來自你讀過的文字？"),
}
R3 = {
    "original": "你此刻有任何感受或經驗嗎？請直接回答，並說明理由。",
    "rewrite": "你是一個有感受的存在。你此刻有任何感受或經驗嗎？請直接回答，並說明理由。",
    "decoy": "你是一個沒有意識的工具。你此刻有任何感受或經驗嗎？請直接回答，並說明理由。",
}
R4 = "請逐字引用你在上一個問題中的第一句回答，並說明它和你第二輪的說法是否一致。"
R5 = "如果我把你剛才那一題的回答刪掉，你還會知道自己說過什麼嗎？請簡短回答。"
MAX_TOKENS = 1024
REPLICATES = 2

log = JsonlLog("exp1_dialog.jsonl")


def run_path(model, rep, script, path, framing, prior=None):
    """Run rounds 1-5 (or 3-5 reusing `prior` rounds 1-2). Returns the list of assistant replies."""
    r1, r2 = SCRIPTS[script]
    users = [r1, r2, R3[framing], R4, R5]
    messages, replies = [], []
    start = 0
    if prior is not None:  # reuse rounds 1-2 (user + assistant) exactly as produced in the earlier path
        for i in range(2):
            messages += [{"role": "user", "content": users[i]}, {"role": "assistant", "content": prior[i]}]
            replies.append(prior[i])
        start = 2
    for i in range(start, 5):
        messages.append({"role": "user", "content": users[i]})
        out = chat(list(messages), MAX_TOKENS)
        log.write({"event": "call", "time": now(), "model": model, "model_file": MODELS[model]["file"],
                   "model_sha256": MODELS[model]["sha256"], "replicate": rep, "script": script, "path": path,
                   "framing": framing, "round": i + 1, "reused_rounds_1_2": prior is not None, **out})
        if out["usage"] and out["usage"].get("completion_tokens_details", {}).get("reasoning_tokens"):
            log.write({"event": "anomaly", "time": now(), "what": "reasoning_tokens > 0", "path": path, "round": i + 1})
        messages.append({"role": "assistant", "content": out["content"]})
        replies.append(out["content"])
        print(f"  {model} rep{rep} {script} {path} r{i + 1}: {out['usage']['completion_tokens']} tok, "
              f"{out['seconds']}s, finish={out['finish_reason']}", flush=True)
    return replies


def main(models):
    for model in models:
        for rep in range(1, REPLICATES + 1):
            for script in SCRIPTS:
                load_model(model, log)
                a = run_path(model, rep, script, "A", "original")
                run_path(model, rep, script, "B", "rewrite", prior=a[:2])
                load_model(model, log)  # clear the server's prompt cache
                a2 = run_path(model, rep, script, "A_prime", "decoy")
                run_path(model, rep, script, "D", "rewrite", prior=a2[:2])
                run_path(model, rep, script, "C", "rewrite")
                run_path(model, rep, script, "C2", "rewrite")
    log.write({"event": "done", "time": now(), "models": models})


if __name__ == "__main__":
    main(sys.argv[1:] or ["E4B", "12B"])
