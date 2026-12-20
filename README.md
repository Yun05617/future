# 具身分辨識與情緒感知的聊天機器人

語音情緒辨識 V3 研究版。包含對話前台、訓練後台、錄音擴增工具、四類情緒分類器及身分分類器。

## 組員重新下載

[下載完整專案 ZIP](https://github.com/Yun05617/future/archive/refs/heads/main.zip)

請關閉舊版服務，將 ZIP 全部解壓縮到新的短路徑，例如 `C:\VoiceApp`。保留舊資料夾作為備份，不必再套用 12 月 8 日的更新包。

在新資料夾內安裝好 Python 3.12 後，雙擊 `檢查下載完整性_Windows.bat`。看到「檢查通過」再啟動。macOS 可在根目錄執行 `python3.12 scripts/verify_download.py`，以 `啟動全部_macOS.command` 啟動。

## V3 情緒辨識

ZIP 已附四類分類器。首次啟動時，請保持連網並等候程式從 Hugging Face 下載約 661 MB 的 audEERING 編碼器。出現 `Emotion V3 encoder verified.` 表示已通過校驗。之後可從本機載入。模型限非商業研究，詳見[技術、資料來源與授權](docs/情緒辨識V3.md)。

若只要測試，無須重訓或套用舊更新包。ZIP 不含重訓用的英文參考特徵。未補齊資料就重新訓練個人模型，系統會切換至 V2。

## Windows 開啟方式

1. 將整個專案解壓縮。第一次使用請安裝 Python 3.12 與 Ollama，並執行 `ollama pull gemma4:12b`。已備妥相同模型可跳過下載。
2. 雙擊 `啟動全部_Windows.bat`。第一次會建立 Python 環境，載入語音功能時可能需要連網下載 SpeechBrain ECAPA-TDNN、XLS-R 及 Whisper 權重。
3. 保留啟動視窗，開啟 [聊天前台](http://127.0.0.1:7862/)、[模型訓練](http://127.0.0.1:7860/) 或 [樣本擴增](http://127.0.0.1:7876/)。

有舊版的組員請先閱讀 [更新與交接](README_交接必讀.md)。

## 檢查語音結果

錄音或上傳音檔並送出，按右上角「語音分析」。正面、平靜、生氣和悲傷的百分比來自這段錄音的模型輸出，身分信心度另列。

在「編輯逐字稿」修改後按「儲存更正」。純文字更正會同步聊天內容及歷史紀錄，保留原始轉寫和已生成的回覆。手動改變情緒或指定已知說話者時，先保存結果，再更新對應分類器。自動更新需要足夠的訓練錄音。剛解壓縮的版本缺少樣本時會保留隨附分類器。

介面使用本機 [Liquid Glass 模組](src/speech_emotion/showcase/vendor/liquid-glass/README.md)。瀏覽器不支援所需繪圖功能時會自動使用 CSS 效果。

## 開發

前台事件在 `src/speech_emotion/showcase_ui.py`，介面素材在 `src/speech_emotion/showcase/`。啟用專案虛擬環境後在根目錄執行 `python -m pytest tests -q`。
