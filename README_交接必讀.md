# 重新安裝與驗收

1. 結束舊版執行中的程式。保留舊資料夾，避免遺失私人錄音和對話。
2. 從 [GitHub 下載專案](https://github.com/Yun05617/future/archive/refs/heads/main.zip)，將全部檔案解壓縮到全新的位置。在同一層應看到 `src`、`assets`、`models`、`workspace`、`tools` 和啟動檔。請勿再次套用舊 ZIP。
3. 安裝 Python 3.12，雙擊 `檢查下載完整性_Windows.bat`。若檔案缺少或不同，先確認解壓縮位置，重新下載並完整解壓。更改程式或自行訓練後的資料夾可能不符合初始校驗。
4. 安裝並開啟 Ollama。在終端機執行 `ollama list`，沒有 `gemma4:12b` 時執行 `ollama pull gemma4:12b`。已安裝相同模型就能直接沿用。
5. 雙擊 `啟動全部_Windows.bat`。首次安裝 Python 套件及語音權重需要網路與磁碟空間，第一次語音分析可能需要較長時間。安裝中斷時請確認網路後再執行一次。
6. 確認啟動視窗的 Local data 指向新資料夾的 `workspace`。若自訂了 `VOICE_PROJECT_WORKSPACE` 或啟動參數，請確認那個位置有新版身分模型。
7. 開啟前台，錄一段話後按右上角「語音分析」。確認四類情緒分數可以顯示，並測試編輯逐字稿、儲存、重新開啟同一筆對話。身分支持度未達 80% 會顯示未知使用者。

## 檔案與訓練

V3 使用 `offline-models/emotion-v3/four_v3.npz`，首次啟動會自動下載約 661 MB 的編碼器並檢查 SHA-256。確認視窗顯示 `Emotion V3 encoder verified.`。下載中斷時請重新啟動。要測試已訓練好的 V3，請直接錄音，無須按訓練。自行重訓 V3 需要另外準備個人錄音及 `training_reference.npz`，缺少參考特徵而重訓個人模型會切換至 V2。

配套的 V2 分類器為 `models/personal_demo.joblib`，身分分類器為 `workspace/03_語音身分辨識/learned_identity.npz`。這兩個檔案已隨本版提供，請勿從舊資料夾搬回舊模型或虛擬環境。

ZIP 供啟動與推論使用，未附原始訓練集、對話、Python 環境、預訓練模型快取與 Ollama 權重。需要完整重訓時請另外備妥經授權的訓練集並備份現有分類器。Git 的既有歷史資料與下載 ZIP 的內容可能不同。
