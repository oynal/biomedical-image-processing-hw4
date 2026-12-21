# 生醫影像處理系統 HW4 繳交資料

**最終成果見 [正式作業報告](06_正式TSR_Frame1975/HW4_Report.md)。** 正式分析採人工判定的 Frame 1975 為袖帶釋放幀，取其後 Frame 1976–2075，共 100 幀。Frame 1962 是前期的平滑熱回升起點，保留在試算記錄與正式判斷圖中。索引一律從 0 起算。

## 六個資料夾

| 資料夾 | 目的與內容 |
| --- | --- |
| `01_三角形影像對位` | 基礎處理。利用三角形 A、B 對位到第 0 幀，保存逐幀座標、品質旗標、前後比較圖與完整序列的預覽影片。配準浮點陣列可從原始檔重建。[配準品質](01_三角形影像對位/Registration_QC.txt) · [對位比較](01_三角形影像對位/02_registration_comparison.png) |
| `02_藍框熱區` | 前期 ROI 選取與量測。藍框中心 (205, 39)，當時的鄰近皮膚框中心 (193, 35)。保存完整 ROI 訊號和在原生座標獨立追蹤的黑體資料。正式 TSR 使用此黑體資料。[藍框定位](02_藍框熱區/blue_roi.png) · [逐幀黑體數值](02_藍框熱區/blue_roi_blackbody_corrected.csv) |
| `03_袖帶釋放判讀` | 前期探索。檢視藍、黃框和黑體的全程曲線、末段動作及候選區間。原報告保留當時尚未採用正式事件幀的狀態。[查核報告](03_袖帶釋放判讀/Release_Review.md) |
| `04_時間差分與釋放候選` | 前期探索。保留四個固定 ROI，包括手腕 (309, 208) 和圈選的較冷區 (272, 158)。計算 10、20、50、100 幀差分，呈現手腕回暖及其他候選時段。正式判斷圖以這裡的手腕數值為來源。[時間差分報告](04_時間差分與釋放候選/Temporal_Difference_Report.md) · [四框位置](04_時間差分與釋放候選/00_roi_locations.png) |
| `05_手腕ROI_TSR_試算` | 局部試算。從熱回升起點 1962 試取 1962–2061，僅在 7 × 7 手腕框內執行四階 TSR。[局部試算報告](05_手腕ROI_TSR_試算/Wrist_TSR_Report.md) |
| `06_正式TSR_Frame1975` | 正式結果。Frame 1976–2075 的全圖逐像素四階 TSR，含完整一、二階陣列、正式判斷圖、代表像素曲線、影像與 CNR。子資料夾 `without_blackbody` 是同窗、同 ROI、同階數的無校正輔助對照。[正式判斷圖](06_正式TSR_Frame1975/figures/04_release_decision.png) · [正式導數圖](06_正式TSR_Frame1975/figures/06_derivative_comparison.png) · [校正對照 CNR](06_正式TSR_Frame1975/without_blackbody/cnr_comparison.csv) |

分析所用的像素值均取自浮點資料。已附的 MP4 用 30 fps 播放，這個速率只用於預覽，原始實驗採樣率未知。

## 原始資料的配置與重建

繳交 ZIP 包含六個成果資料夾、分析和配置程式、圖表、報告、影片、數值表及完整 TSR 導數陣列。**原始資料集和約 1.68 GB 的 `registered_all.npy` 另行放置。** 最終資料夾路徑如下：

```text
作業四/
├── 紅外線作業資料/
│   ├── Readme.pdf
│   ├── Week10_IR.pdf
│   └── 20241211_1/
│       ├── temp4envi
│       └── temp4envi.hdr
└── HW4_Submission/
    ├── requirements.txt
    └── 01_三角形影像對位/
        └── registered_all.npy  ← 執行配準程式後產生
```

將課程提供的 `紅外線作業資料.zip` 解壓到 `HW4_Submission` **旁邊**的 `紅外線作業資料`。確定無副檔名的 `temp4envi` 與 `temp4envi.hdr` 同一層，直接置於 `紅外線作業資料/20241211_1/`。核對 `temp4envi` 的大小為 **1,680,384,000 bytes**。將課程簡報 PDF 放在同層資料夾的 `Week10_IR.pdf` 供報告引用。README 與簡報供核對教材，程式讀入的是 ENVI 檔與 Header。

執行第一個配準命令即會重新建立 `01_三角形影像對位/registered_all.npy`、`tracking.csv` 及配準圖。重建結果應為形狀 `(2735, 240, 320)` 的 Float64 陣列，座標順序是 `[frame,y,x]`。若已有同一版配準陣列和追蹤 CSV，可將兩者直接放回 `01_三角形影像對位/` 並沿用。其餘分析只讀這些輸入。

## 環境

使用 **Python 3.12**。實測版本為 Python 3.12.7，直接依賴的版本列於 [requirements.txt](requirements.txt)。pip 會處理 Matplotlib 等套件的間接相依。MP4 匯出另需終端機可以執行的 **ffmpeg（含 libx264 編碼器）**。繳交包已包含逐幀黑體 CSV，僅重跑數值分析時可直接沿用。若也要重建該 CSV，就執行下方的 `--blackbody-video` 命令。

從解壓後的 `HW4_Submission` 執行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 重現順序

### 配準與數值分析

```bash
python "01_三角形影像對位/HW4_Registration.py"
python "02_藍框熱區/HW4_Blue_ROI.py"
python "03_袖帶釋放判讀/HW4_Release_Review.py"
python "04_時間差分與釋放候選/HW4_Temporal_Difference.py"
python "05_手腕ROI_TSR_試算/HW4_Wrist_TSR.py"
python "06_正式TSR_Frame1975/HW4_TSR.py"
python "06_正式TSR_Frame1975/HW4_TSR_Supplement.py"
```

若須同步重建 `blue_roi_blackbody_corrected.csv`，在第 02 步執行後、第 03 步開始前先執行下列 `--blackbody-video` 命令。第 06 步先做正式校正流程，再執行補強程式。補強程式讀取已算好的正式導數，另將無校正結果寫到 `06_正式TSR_Frame1975/without_blackbody/`。

### 重建已附影片

```bash
python "01_三角形影像對位/HW4_Registration_Preview.py"
python "02_藍框熱區/HW4_Blue_ROI.py" --video
python "02_藍框熱區/HW4_Blue_ROI.py" --blackbody-video
python "04_時間差分與釋放候選/HW4_Temporal_Difference.py" --marked-video
```

各程式預設將結果寫回所在階段的資料夾，可用 `--output` 另存。後續程式按此文件的既定相對路徑尋找輸入，完整重跑請使用預設路徑。正式陣列的第 0 張影像對應原始 Frame 1976，可用 `np.load(..., mmap_mode="r")` 讀取。請使用第 06 階段的 [報告檢核表](06_正式TSR_Frame1975/HW4_Report.md) 核對老師的五項要求。
