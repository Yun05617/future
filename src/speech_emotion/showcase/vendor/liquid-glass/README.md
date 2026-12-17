# 本機液態玻璃模組

本目錄以 Apache-2.0 授權的 [robinWongM/liquid-glass v0.2.0](https://github.com/robinWongM/liquid-glass/tree/15eb3b6885e6100fc10e29cfff69016a3021b8e6) 為基礎，固定使用版本 `15eb3b6885e6100fc10e29cfff69016a3021b8e6`。原作者為 Robin Wong。原始授權及第三方聲明見 [LICENSE](LICENSE) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 執行方式

`renderer.js` 已建置完成，前台從本機載入。使用者不需要安裝 Node 或連到示範網站。上層的 `liquid.js` 將 `GlassRenderer` 連到錄音鍵、輸入列、辨識狀態列、語音工具列、歷史側欄、分析面板、新增對話鍵、儲存更正鍵及可見聊天氣泡。`Flex`、`fluidSpring` 及 `advanceFluid` 負責按壓回彈及錄音鍵的形狀變化。

每塊畫布只擷取對應區域的石英白背景和玻璃材質，文字、對話紀錄和原生輸入元件留在畫布外。頁面會自行檢查瀏覽器是否支援 WebGPU 及 HTML-in-Canvas。若功能不齊，或繪圖裝置無法使用，則改用 CSS 與 SVG 呈現。畫面會遵照系統的減少動態及提高對比選項。

## 維護方式

在專案根目錄使用 Node.js 24 及上述版本的原始碼資料夾執行以下命令。

```powershell
node scripts/build_liquid_glass.mjs "D:\source\liquid-glass"
```

建置程式從上游 `src/glass` 擷取 41 個相依模組，核對輸入的 SHA-256，轉譯 TypeScript 並組合成單一 JavaScript 模組。專案使用原生 DOM 更新，另加上繪圖失敗通知以便切換備援。這個版本沒有打包 React 元件、上游示範網頁、圖示集或字型。更新上游時，請先檢查授權、API 和差異，再調整版本與雜湊值。

在前台開發者工具檢查 `#workspace` 的 `data-glass-engine` 可確認目前採用 `webgpu` 或 `css`。完整模式最多同時呈現六個玻璃氣泡，捲出畫面的氣泡會釋放繪圖資源。Windows 測試時可在瀏覽器開啟高對比模式，再關閉以確認材質可以重新載入。
