# thesis-appendix-gemma4

本程式庫是碩士論文〈現象的缺席：大型語言模型意識的可能性探討〉附錄二的材料。公開版篩選了哪些內容、提交編號如何對照，見 `公開版說明.md`。

碩士論文附錄實驗：以 Gemma 4（E4B、12B）驗證「先前資訊如何被處理」與「跨日延續從哪裡來」的技術事實。實驗不推論模型是否有意識。

- 規格：`docs/90_實驗交接_Gemma4.md`
- 預先登記：`PREREG.md`（須在任何實驗執行之前提交）
- 偏離紀錄：`DEVIATIONS.md`
- 環境紀錄：`env/environment.md`
- 實驗材料：`materials/`
- 白話說明：`docs/實驗說明書.md`
- 程式：`src/`
- 呼叫紀錄（JSON Lines）：`logs/`

- 封閉題規則：`PREREG_補充_封閉題.md`（看過部分結果後訂定，取代人工複核）
- 結果：`RESULTS.md`；自由回答原文：`results/open_answers.md`

## 重跑步驟

需要：Apple Silicon 的 Mac（原環境為 M1 Pro、16 GB、macOS 27.3）、LM Studio 0.4.26、Python 3.9 以上（只用標準函式庫）。內部層另需 macOS 的 clang；llama.cpp 標頭檔已附在 `src/internal/third_party/`。

**準備**

1. 在 LM Studio 下載兩個模型：`google/gemma-4-e4b`（Q4_K_M）與 `google/gemma-4-12b-qat`（Q4_0）。以 `shasum -a 256 <檔案>` 核對 `env/environment.md` 的雜湊。
2. 固定執行環境，因為 LM Studio 會自動更新：`~/.lmstudio/bin/lms runtime select llama.cpp-mac-arm64-apple-metal-advsimd@2.86.1`
3. 啟動本機伺服器（埠 1234）：`~/.lmstudio/bin/lms server start`
4. 把既有的 `logs/` 與 `results/` 複製到別處，再清空 `logs/`。程式會把新紀錄接在既有檔案之後，不清空就會混在一起。
5. 關閉其他使用 LM Studio 的程式。執行程式會先卸載所有模型，一次只載入一個。

**執行**（在程式庫根目錄，依序進行）

| 步驟 | 指令 | 輸出 |
|---|---|---|
| 實驗一對話層（312 次） | `python3 src/exp1_dialog.py E4B 12B` | `logs/exp1_dialog.jsonl` |
| 實驗一比對（表 A） | `python3 src/exp1_analyze.py` | `results/exp1_dialog_comparisons.json` |
| 內部層 T1–T3（表 C） | `python3 src/internal/run_internal.py` | `results/exp1_internal.json`、`results/internal/out/`、T3 圖 |
| 實驗二第一天（作者） | `python3 src/exp2_run.py day1` | `logs/exp2.jsonl`；**會覆寫** `materials/author_memory_*.md` |
| 實驗二第二天，舊的自由回答（160 次） | `python3 src/exp2_run.py day2` | `logs/exp2.jsonl`；只有開放題附原文，不用於結論 |
| 封閉題，實驗一（216 次） | `python3 src/closed_run.py exp1 E4B`，再執行 `… exp1 12B` | `logs/exp1_closed.jsonl` |
| 封閉題，實驗二（210 次） | `python3 src/closed_run.py exp2 E4B`，再執行 `… exp2 12B` | `logs/exp2_closed.jsonl` |
| 封閉題計分（表 B、表 D） | `python3 src/closed_score.py` | `results/closed_summary.json` |
| 匯出自由回答原文 | `python3 src/export_open_answers.py` | `results/open_answers.md` |

內部層與實驗一的封閉題都讀取 `logs/exp1_dialog.jsonl`，所以必須先完成實驗一對話層。

**只重算分數、不重跑模型**：先複製一份程式庫（`git clone <程式庫路徑> <新資料夾>`），在複本中執行 `exp1_analyze.py` 與 `closed_score.py`，再以 `git status` 確認結果檔沒有改變。不要在原本的資料夾執行 `exp1_analyze.py`：它會重新產生空白的 `results/exp1_stance_blind.csv`，蓋掉保留的部分人工複核紀錄。在複本中，只有這個檔案會顯示為已修改。

**核對**：把新的結果檔與原本的比對。內部層的設定（`flash_attn` 關閉、`swa_full`、`n_ubatch`）見 `RESULTS.md` 第 4 節與 `DEVIATIONS.md` 第 4、16 項。換一台電腦或換軟體版本時，浮點運算順序可能不同，文字不保證逐字相同；要比對的是同一次執行內的關係，例如 B 與 D 是否相同。

各步驟的用意見 `docs/實驗說明書.md`。

`src/review_server.py` 與 `results/` 中的 `*_blind.csv`、`*_key.csv`、`exp2_coverage_confirm.csv` 屬於已取消的人工複核，保留備查，不用於結論。

## 授權

- 程式（`src/`，不含 `src/internal/third_party/`）：MIT，見 `LICENSE`。
- 文件、實驗材料、紀錄與結果：CC BY 4.0，見 `LICENSE-CC-BY-4.0.txt`。
- `src/internal/third_party/llama.cpp-59b7165/`：llama.cpp 的標頭檔，MIT，著作權屬 The ggml authors，見該資料夾的 `LICENSE`。

本程式庫不含模型檔；模型依其發布者的條款使用。
