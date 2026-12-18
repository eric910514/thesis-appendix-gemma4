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

重跑步驟會在程式完成後補上。

## 人工複核填表

```bash
python3 src/review_server.py
```

開啟 http://127.0.0.1:8765 。點選即寫回 `results/` 的三份複核表；不讀取、不提供解碼表。判定標準見 `docs/實驗說明書.md` §11。
