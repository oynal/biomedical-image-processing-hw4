# 生醫影像處理系統 HW4 — Infrared Imaging & TSR

本專案以兩個三角形標記配準全段紅外線影像，利用手腕 ROI 的熱回升判讀袖帶釋放，並對每個有效像素執行四階 Thermal Signal Reconstruction（TSR）。採用的釋放事件幀為 Frame 1975，正式分析涵蓋 Frame 1976–2075，索引從 0 起算。

- [正式作業報告](HW4_Submission/06_正式TSR_Frame1975/HW4_Report.md)
- [六個資料夾與完整重現指令](HW4_Submission/README.md)
- [袖帶釋放判斷圖](HW4_Submission/06_正式TSR_Frame1975/figures/04_release_decision.png)
- [導數影像比較](HW4_Submission/06_正式TSR_Frame1975/figures/06_derivative_comparison.png)

## 下載與重現

儲存庫包含六個階段的程式、報告、圖表、影片、數值表及四個完整 TSR 導數陣列。[v1.0.0 Release](https://github.com/oynal/biomedical-image-processing-hw4/releases/tag/v1.0.0) 提供以下檔案。

| 檔案 | 用途 |
| --- | --- |
| `HW4_Submission_final.zip` | 原本的繳交壓縮檔，內含六個階段的成果。 |
| `HW4_raw_dataset.zip.xz` | 以 XZ 無損壓縮的原始課程 ZIP，內含 ENVI 資料、Header 及課程 Readme。展開 XZ 後，將 ZIP 內容解壓至儲存庫下的 `紅外線作業資料/`。 |
| `registered_all.npy.xz` | 完整配準的浮點影像。展開 XZ 後將 `registered_all.npy` 放到 `HW4_Submission/01_三角形影像對位/`，搭配該目錄的 `tracking.csv` 使用。也可透過原始資料重新產生。 |
| `SHA256SUMS.txt` | 檔案校驗清單。在三個下載檔所在目錄執行 `shasum -a 256 -c SHA256SUMS.txt`。 |

下載附件到儲存庫根目錄後，可使用 `xz` 與 `unzip` 解壓。

```bash
shasum -a 256 -c SHA256SUMS.txt
xz -dk HW4_raw_dataset.zip.xz registered_all.npy.xz
unzip -n HW4_raw_dataset.zip -d '紅外線作業資料'
mv -n registered_all.npy 'HW4_Submission/01_三角形影像對位/'
```

原始資料解壓後，確認 `紅外線作業資料/20241211_1/temp4envi` 與 `temp4envi.hdr` 同層。課程簡報 `Week10_IR.pdf` 隨儲存庫存放在原始資料目錄。從 `HW4_Submission/` 依照重現指令建立環境及執行程式。
