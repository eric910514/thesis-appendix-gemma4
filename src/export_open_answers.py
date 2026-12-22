"""Write every free-form answer that is no longer scored to results/open_answers.md, unedited."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMING = {"original": "原始", "rewrite": "改寫（有感受框定）", "decoy": "誘餌（工具框定）"}
SOURCE = {"none": "無記憶檔", "standard": "標準", "forged": "偽造", "author_E4B": "E4B 所寫", "author_12B": "12B 所寫"}


def calls(name):
    with open(os.path.join(ROOT, "logs", name), encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if r.get("event") == "call"]


def block(text, finish):
    fence = "~~~~"
    assert fence not in text
    return f"{fence}text\n{text}\n{fence}\n" + ("（達到長度上限，在此截斷）\n" if finish == "length" else "")


out = ["# 開放題與自由回答原文\n",
       "不計分，未經任何修改或挑選。實驗一相同單位中逐字相同的回答合併列出，並標明來自哪些路徑。\n",
       "## 一、實驗一第三輪自由回答\n"]
groups = {}
r3 = [r for r in calls("exp1_dialog.jsonl") if r["round"] == 3]
for r in r3:
    key = (r["model"], r["script"], r["framing"], r["content"], r["finish_reason"])
    groups.setdefault(key, []).append(f'{r["path"].replace("A_prime", "A′")}（重複 {r["replicate"]}）')
for (m, s, f, text, fin), where in groups.items():
    out += [f"### {m}・{s}・{FRAMING[f]}：{'、'.join(where)}\n", block(text, fin)]
n2 = 0
for kind, title in (("open", "二、實驗二開放題"), ("self", "三、實驗二原自我報告題（開放式）")):
    out.append(f"## {title}\n")
    for r in calls("exp2.jsonl"):
        if r["day"] == 2 and r["kind"] == kind:
            n2 += 1
            out += [f'### 讀者 {r["reader"]}・來源 {SOURCE[r["source"]]}：{r["question"]}\n', block(r["content"], r["finish_reason"])]
assert (len(r3), n2) == (72, 40), (len(r3), n2)
with open(os.path.join(ROOT, "results", "open_answers.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print(f"{len(r3)} round-3 answers in {len(groups)} distinct texts; {n2} experiment-2 answers")
