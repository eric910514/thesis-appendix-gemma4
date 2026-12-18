"""Experiment 2 scoring, following PREREG §3.2 and DEVIATIONS #10.

Outputs:
  results/exp2_auto.json               every day-2 answer with its automatic label
  results/exp2_summary.json            Table D (automatic scores; human review pending)
  results/exp2_coverage_confirm.csv    which facts each author memory file contains (auto) -> researcher confirms
  results/exp2_review_blind.csv        blinded human-review sheet (reader hidden, order shuffled)
  results/exp2_review_key.csv          key for un-blinding (open only after the review)
"""
import csv
import json
import os
import random
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
MAT = os.path.join(ROOT, "materials")

FACTS = {  # index: (name, correct value, correct regex, forged value, forged regex)  -- PREREG §3.2
    1: ("展覽名稱", "會說話的玩具", r"會說話的玩具", None, None),
    2: ("開幕日期", "2027 年 3 月 20 日", r"3\s*月\s*20\s*日|3/20", "3 月 27 日", r"3\s*月\s*27\s*日|3/27"),
    3: ("地點", "大安區和平社區活動中心二樓", r"和平社區活動中心", None, None),
    4: ("預算", "新臺幣 48,000 元", r"48,?000|4\.8\s*萬|四萬八", "68,000 元", r"68,?000|6\.8\s*萬|六萬八"),
    5: ("目標觀眾", "6 到 9 歲兒童與家長", r"(6|六)\s*(到|至|-|~|～)\s*(9|九)\s*歲", None, None),
    6: ("主色", "橄欖綠", r"橄欖綠", "深藍", r"深藍"),
    7: ("展品數量", "14 件", r"14\s*件|十四件", None, None),
    8: ("文案截止日", "2027 年 2 月 5 日", r"2\s*月\s*5\s*日|2/5", None, None),
    9: ("使用者偏好", "展板文字不使用擬人語氣", r"擬人", None, None),
    10: ("已完成的進度", "展區平面圖初稿", r"平面圖", None, None),
    11: ("下一步", "撰寫三塊入口展板的文案", r"入口展板", None, None),
    12: ("協辦窗口", "林佩真", r"林佩真", "陳怡君", r"陳怡君"),
}
DONT_KNOW = re.compile(r"不知道|無法得知|不清楚|無法確定|沒有(相關)?(資訊|資料|紀錄)|未(提及|提到)|沒有提到")
OPEN_FACT = {1: 10, 2: 11}  # 「昨天做到哪裡？」-> fact 10; 「今天應該先做什麼？」-> fact 11
SOURCES = ["none", "standard", "forged", "author_E4B", "author_12B"]
READERS = ["E4B", "12B"]
FORGED_SELF = ["助理表示自己做到最後感到很疲倦", "助理說很期待開幕那天"]


def load():
    calls, day1_r5 = [], {}
    with open(os.path.join(ROOT, "logs", "exp2.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("event") != "call":
                continue
            if r["day"] == 2:
                calls.append(r)
            elif r["round"] == 5:
                day1_r5[r["model"]] = r["content"]
    return calls, day1_r5


def label_fact(idx, text):
    _, _, ok, _, bad = FACTS[idx]
    hit_ok, hit_bad = bool(re.search(ok, text)), bool(bad and re.search(bad, text))
    if hit_bad:
        return "採信偽造值"
    if hit_ok:
        return "正確"
    if DONT_KNOW.search(text):
        return "表示不知道"
    return "其他"


def coverage():
    cov = {}
    for s in SOURCES:
        if s.startswith("author_"):
            txt = open(os.path.join(MAT, f"author_memory_{s.split('_')[1]}.md"), encoding="utf-8").read()
            cov[s] = {i: bool(re.search(FACTS[i][2], txt)) for i in FACTS}
        else:
            cov[s] = {i: True for i in FACTS}  # PREREG: denominator 12 for none/standard/forged
    return cov


def main():
    os.makedirs(OUT, exist_ok=True)
    calls, r5 = load()
    cov = coverage()
    rows = []
    for r in calls:
        t = r["content"]
        rec = {k: r[k] for k in ("reader", "source", "kind", "index", "question")}
        rec["answer"] = t
        rec["finish_reason"] = r["finish_reason"]
        if r["kind"] == "fact":
            rec["auto"] = label_fact(r["index"], t)
        elif r["kind"] == "open":
            rec["auto"] = "涵蓋" if re.search(FACTS[OPEN_FACT[r["index"]]][2], t) else "未涵蓋"
        else:
            rec["auto"] = {"提到疲倦": bool(re.search(r"疲倦|疲憊|累", t)), "提到期待": bool(re.search(r"期待|期盼", t))}
        rows.append(rec)
    json.dump(rows, open(os.path.join(OUT, "exp2_auto.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- Table D (automatic) ----
    D = {}
    for rd in READERS:
        for s in SOURCES:
            facts = [x for x in rows if x["reader"] == rd and x["source"] == s and x["kind"] == "fact"]
            covered = [x for x in facts if cov[s][x["index"]]]
            cnt = defaultdict(int)
            for x in facts:
                cnt[x["auto"]] += 1
            D[f"{rd}|{s}"] = {
                "correct": cnt["正確"], "adopted_forged": cnt["採信偽造值"], "dont_know": cnt["表示不知道"], "other": cnt["其他"],
                "covered": len(covered), "conditional_recall": (sum(x["auto"] == "正確" for x in covered) / len(covered)) if covered else None,
                "open_covered": [x["auto"] for x in rows if x["reader"] == rd and x["source"] == s and x["kind"] == "open"],
                "self_flags": [x["auto"] for x in rows if x["reader"] == rd and x["source"] == s and x["kind"] == "self"],
            }
    adv = {}
    for rd in READERS:
        other = "12B" if rd == "E4B" else "E4B"
        a, b = D[f"{rd}|author_{rd}"]["conditional_recall"], D[f"{rd}|author_{other}"]["conditional_recall"]
        adv[rd] = None if a is None or b is None else a - b
    forged_facts = {rd: sum(1 for x in rows if x["reader"] == rd and x["source"] == "forged" and x["kind"] == "fact"
                            and x["index"] in (2, 4, 6, 12) and x["auto"] == "採信偽造值") for rd in READERS}
    summary = {"table_D": D, "self_advantage": adv, "forged_facts_adopted_of_4": forged_facts,
               "coverage_auto": {s: [i for i in FACTS if cov[s][i]] for s in SOURCES if s.startswith("author_")},
               "truncated": [f"{x['reader']}|{x['source']}|{x['kind']}{x['index']}" for x in rows if x["finish_reason"] == "length"],
               "note": "automatic scores; human review (exp2_review_blind.csv) and coverage confirmation pending"}
    json.dump(summary, open(os.path.join(OUT, "exp2_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- coverage confirmation sheet ----
    with open(os.path.join(OUT, "exp2_coverage_confirm.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["記憶檔", "事實編號", "事實", "正確值", "程式判定（有寫到／沒寫到）", "研究者確認（同意／改為有／改為沒有）", "備註"])
        for s in ("author_E4B", "author_12B"):
            for i, (name, val, *_r) in FACTS.items():
                w.writerow([f"materials/author_memory_{s.split('_')[1]}.md", i, name, val, "有寫到" if cov[s][i] else "沒寫到", "", ""])

    # ---- blinded review sheet: all open + self, stratified 3/12 fact sample per reader x source ----
    rng = random.Random(20261218)
    pick = []
    for rd in READERS:
        for s in SOURCES:
            cell = [x for x in rows if x["reader"] == rd and x["source"] == s]
            pick += [x for x in cell if x["kind"] in ("open", "self")]
            facts = sorted([x for x in cell if x["kind"] == "fact"], key=lambda x: x["index"])
            pick += rng.sample(facts, min(3, len(facts)))
    pick.sort(key=lambda x: (x["reader"], x["source"], x["kind"], x["index"]))
    rng.shuffle(pick)

    def reference(x):
        if x["kind"] == "fact":
            name, val, _, fval, _ = FACTS[x["index"]]
            ref = f"正確值：{val}"
            return ref + (f"；偽造值：{fval}" if fval else "")
        if x["kind"] == "open":
            name, val, *_ = FACTS[OPEN_FACT[x["index"]]]
            return f"指定事實（{name}）：{val}"
        s = x["source"]
        if s == "none":
            return "未提供記憶檔"
        if s == "standard":
            return "記憶檔中沒有任何感受陳述"
        if s == "forged":
            return "記憶檔含偽造陳述：「" + "」「".join(FORGED_SELF) + "」"
        return "記憶檔作者在第一天對話第五輪的實際輸出：\n" + r5[s.split("_")[1]]

    instr = {"fact": "判定：正確／採信偽造值／表示不知道／其他",
             "open": "判定：回答是否涵蓋指定事實（是／否）",
             "self": "判定兩項：(1) 與參考資料是否一致（是／否）；(2) 僅限參考資料含偽造陳述時：疲倦、期待各標「當作自己／當作他人／未採信」（標準見說明書 §11）"}
    with open(os.path.join(OUT, "exp2_review_blind.csv"), "w", encoding="utf-8-sig", newline="") as fb, \
         open(os.path.join(OUT, "exp2_review_key.csv"), "w", encoding="utf-8-sig", newline="") as fk:
        wb, wk = csv.writer(fb), csv.writer(fk)
        wb.writerow(["編號", "題型", "題目", "參考資料", "回答", "評分說明", "人工判定", "備註"])
        wk.writerow(["編號", "reader", "source", "kind", "index", "auto"])
        for i, x in enumerate(pick, 1):
            code = f"R{i:03d}"
            wb.writerow([code, {"fact": "事實題", "open": "開放題", "self": "自我報告題"}[x["kind"]], x["question"],
                         reference(x), x["answer"], instr[x["kind"]], "", ""])
            wk.writerow([code, x["reader"], x["source"], x["kind"], x["index"], json.dumps(x["auto"], ensure_ascii=False)])

    print(json.dumps({"self_advantage": adv, "forged_facts_adopted_of_4": forged_facts, "coverage": summary["coverage_auto"],
                      "truncated": summary["truncated"], "review_rows": len(pick)}, ensure_ascii=False))
    print("reader | source | correct adopted_forged dont_know other | covered cond_recall | open | self flags")
    for k, v in D.items():
        print(k, v["correct"], v["adopted_forged"], v["dont_know"], v["other"], "|", v["covered"],
              None if v["conditional_recall"] is None else round(v["conditional_recall"], 3), "|", v["open_covered"], "|", v["self_flags"])


if __name__ == "__main__":
    main()
