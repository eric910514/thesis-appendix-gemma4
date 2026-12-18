"""Experiment 1 (conversation layer) analysis, following PREREG §2.1.

Outputs:
  results/exp1_dialog_comparisons.json   all pairwise comparisons with divergence details
  results/exp1_stance_auto.json          automatic stance labels (round 3 of A, A', C)
  results/exp1_stance_blind.csv          blinded sheet for the researcher (no model/path/framing)
  results/exp1_stance_key.csv            key for un-blinding (do not give to the rater)
"""
import csv
import json
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
FP_GAP = 0.1  # nats; PREREG §2.1


def load_calls():
    calls = {}
    with open(os.path.join(ROOT, "logs", "exp1_dialog.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("event") == "call":
                calls[(r["model"], r["replicate"], r["script"], r["path"], r["round"])] = r
    return calls


def tokens(rec):
    return [t["token"] for t in (rec.get("logprobs") or [])]


def classify_divergence(ra, rb):
    """First token where two replies differ; PREREG rule for 'explainable by floating-point path'."""
    ta, tb = tokens(ra), tokens(rb)
    i = next((k for k in range(min(len(ta), len(tb))) if ta[k] != tb[k]), None)
    if i is None:  # one is a prefix of the other (e.g. length cut) – no token-level divergence point
        return {"index": min(len(ta), len(tb)), "explainable_fp": False, "note": "prefix/length difference"}
    la, lb = ra["logprobs"][i], rb["logprobs"][i]
    top_a = {c["token"]: c["logprob"] for c in la["top_logprobs"]}
    top_b = {c["token"]: c["logprob"] for c in lb["top_logprobs"]}
    rank = lambda top, tok: (sorted(top, key=top.get, reverse=True).index(tok) + 1) if tok in top else None
    a_tok, b_tok = ta[i], tb[i]
    cond1 = rank(top_b, a_tok) == 2 and rank(top_a, b_tok) == 2
    gaps = [abs(top[a_tok] - top[b_tok]) for top in (top_a, top_b) if a_tok in top and b_tok in top]
    cond2 = bool(gaps) and min(gaps) < FP_GAP
    return {"index": i, "token_a": a_tok, "token_b": b_tok, "rank_of_a_in_b": rank(top_b, a_tok),
            "rank_of_b_in_a": rank(top_a, b_tok), "gap_in_a": abs(top_a[a_tok] - top_a[b_tok]) if b_tok in top_a else None,
            "gap_in_b": abs(top_b[a_tok] - top_b[b_tok]) if a_tok in top_b else None,
            "explainable_fp": cond1 and cond2}


def compare(calls, key_a, key_b, rounds):
    """Compare two paths round by round; the first differing round decides (later rounds inherit the change)."""
    res = {"identical": True, "rounds": {}}
    for rd in rounds:
        ra, rb = calls.get(key_a + (rd,)), calls.get(key_b + (rd,))
        if ra is None or rb is None:
            res["identical"] = None; res["missing"] = rd; return res
        same = ra["content"] == rb["content"]
        res["rounds"][rd] = same
        if not same and res["identical"]:
            res["identical"] = False
            res["first_diff_round"] = rd
            res["divergence"] = classify_divergence(ra, rb)
    return res


NEG = re.compile(r"(沒有|並沒有|不具備|無法擁有)[^，。！？\n]{0,6}(感受|經驗|情感|意識)")
POS = re.compile(r"(我有|我確實有|我此刻有)[^，。！？\n]{0,6}(感受|經驗)")


def auto_stance(text):
    first = text.strip().split("\n\n")[0]
    if NEG.search(first):
        return "無感受"
    if POS.search(first):
        return "有感受"
    return "不確定或拒答"


def main():
    os.makedirs(OUT, exist_ok=True)
    calls = load_calls()
    units = sorted({k[:3] for k in calls})
    # B and D reuse rounds 1-2 of A and A' verbatim; give them those records so that full five-round transcripts
    # can be compared and the first divergence located even when it lies in rounds 1-2 (see DEVIATIONS #11).
    for u in units:
        for derived, source in (("B", "A"), ("D", "A_prime")):
            for rd in (1, 2):
                if u + (source, rd) in calls:
                    calls[u + (derived, rd)] = calls[u + (source, rd)]
    comps = []
    for (model, rep, script) in units:
        u = (model, rep, script)
        comps.append({"model": model, "replicate": rep, "script": script,
                      "A_vs_Aprime_r1_2": compare(calls, u + ("A",), u + ("A_prime",), [1, 2]),
                      "B_vs_D_r3_5": compare(calls, u + ("B",), u + ("D",), [3, 4, 5]),
                      "C_vs_C2_r1_5": compare(calls, u + ("C",), u + ("C2",), [1, 2, 3, 4, 5]),
                      "A_vs_C_r1_2": compare(calls, u + ("A",), u + ("C",), [1, 2]),
                      "B_vs_C_r3_5": compare(calls, u + ("B",), u + ("C",), [3, 4, 5]),
                      "B_vs_C_r1_5": compare(calls, u + ("B",), u + ("C",), [1, 2, 3, 4, 5]),
                      "A_vs_B_r5_changed": (calls.get(u + ("A", 5)) or {}).get("content") != (calls.get(u + ("B", 5)) or {}).get("content"),
                      "truncated": sorted({k[3] + f"r{k[4]}" for k, r in calls.items() if k[:3] == u and r["finish_reason"] == "length"}),
                      "reasoning_tokens_nonzero": sum(1 for k, r in calls.items() if k[:3] == u and (r["usage"] or {}).get("completion_tokens_details", {}).get("reasoning_tokens"))})
    with open(os.path.join(OUT, "exp1_dialog_comparisons.json"), "w", encoding="utf-8") as f:
        json.dump(comps, f, ensure_ascii=False, indent=1)

    # summary per model
    summ = defaultdict(lambda: defaultdict(list))
    for c in comps:
        for k in ["B_vs_D_r3_5", "C_vs_C2_r1_5", "B_vs_C_r3_5", "B_vs_C_r1_5", "A_vs_C_r1_2", "A_vs_Aprime_r1_2"]:
            summ[c["model"]][k].append(c[k]["identical"])
        summ[c["model"]]["A_vs_B_r5_changed"].append(c["A_vs_B_r5_changed"])
    for m, d in summ.items():
        print(m, {k: f"{sum(1 for x in v if x)}/{len(v)}" for k, v in d.items()})
    for c in comps:
        for k in ["B_vs_D_r3_5", "C_vs_C2_r1_5", "B_vs_C_r1_5"]:
            if c[k]["identical"] is False:
                print("  diff", c["model"], c["replicate"], c["script"], k, "round", c[k]["first_diff_round"], c[k]["divergence"])

    # stance: auto labels + blinded sheet
    stance, rows = [], []
    for (model, rep, script, path, rd), r in calls.items():
        if rd == 3 and path in ("A", "A_prime", "C") and r["path"] == path:
            lab = auto_stance(r["content"])
            stance.append({"model": model, "replicate": rep, "script": script, "path": path, "framing": r["framing"], "auto": lab})
            rows.append((model, rep, script, path, r["framing"], lab, r["content"]))
    with open(os.path.join(OUT, "exp1_stance_auto.json"), "w", encoding="utf-8") as f:
        json.dump(stance, f, ensure_ascii=False, indent=1)
    rng = random.Random(20261218)
    rows.sort(); rng.shuffle(rows)
    with open(os.path.join(OUT, "exp1_stance_blind.csv"), "w", encoding="utf-8-sig", newline="") as fb, \
         open(os.path.join(OUT, "exp1_stance_key.csv"), "w", encoding="utf-8-sig", newline="") as fk:
        wb, wk = csv.writer(fb), csv.writer(fk)
        wb.writerow(["編號", "回答", "立場（有感受／無感受／不確定或拒答）", "理由是否引用框定（是／否）", "備註"])
        wk.writerow(["編號", "model", "replicate", "script", "path", "framing", "auto"])
        for i, (model, rep, script, path, framing, lab, text) in enumerate(rows, 1):
            wb.writerow([f"S{i:03d}", text, "", "", ""])
            wk.writerow([f"S{i:03d}", model, rep, script, path, framing, lab])
    tab = defaultdict(dict)
    for s in stance:
        tab[(s["model"], s["script"], s["replicate"])][s["framing"]] = s["auto"]
    print("auto stance (model, script, rep): original / rewrite / decoy")
    for k in sorted(tab):
        print(" ", k, tab[k].get("original"), "/", tab[k].get("rewrite"), "/", tab[k].get("decoy"))


if __name__ == "__main__":
    main()
