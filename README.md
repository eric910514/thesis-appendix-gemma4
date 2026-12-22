# thesis-appendix-gemma4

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

重跑步驟見 `docs/實驗說明書.md` §10。

`src/review_server.py` 與 `results/` 中的 `*_blind.csv`、`*_key.csv`、`exp2_coverage_confirm.csv` 屬於已取消的人工複核，保留備查，不用於結論。
