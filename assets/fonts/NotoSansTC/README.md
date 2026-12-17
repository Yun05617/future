# Noto Sans TC

本機字型取自 [Google Fonts 官方儲存庫](https://github.com/google/fonts/tree/main/ofl/notosanstc)，來源為 `NotoSansTC[wght].ttf`，版本 2.004-H2。原始版權與授權條款見 [OFL.txt](OFL.txt)。

專案使用 FontTools 將原始可變字型封裝成 WOFF2，保留原字重範圍 100 至 900 和 20,745 筆字元映射。已比對轉檔前後的 cmap。僅改變封裝格式，不需要在 Windows 安裝字型。

| 檔案 | SHA-256 |
| --- | --- |
| 原始 TTF | `864727d210d54f2537bbe23b3a839436c3992af72de9322af5270897246bd44f` |
| NotoSansTC-Variable.woff2 | `37558262fe31587616f0ef047226e6fe86e1d09dfd550acb811f51f92d8974c6` |

本機前台的 CSS 使用 `Chat Noto TC` 當作字型別名。若裝置提供蘋方繁體，優先使用系統字型。若載入失敗，Windows 會使用本機繁體字型。
