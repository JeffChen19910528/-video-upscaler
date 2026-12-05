# 影片超解析度放大工具

[English](README.en.md) | 繁體中文

將低解析度影片（如 640×480）升級為高清畫質（720p / 1080p / 4K），提供三種使用方式：

| 使用方式 | 說明 | 適合對象 |
|----------|------|----------|
| `start.bat` 雙擊啟動 | 圖形介面，含所有功能與即時進度 | 一般使用者 |
| `batch_upscale.py` | 命令列批次轉檔 | 進階 / 自動化 |
| `upscale.py` | 命令列單一影片 | 進階 / 腳本整合 |

---

## 系統需求

| 項目 | 需求 |
|------|------|
| 作業系統 | Windows 10 / 11 |
| Python | 3.10 以上 |
| FFmpeg | 見安裝步驟 |
| GPU | 選用（AI 模式有 GPU 快 10 倍以上） |

---

## 安裝

### Step 1：安裝 FFmpeg（必要）

開啟 PowerShell，執行：

```powershell
winget install --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
```

安裝後**重新開啟**終端機讓 PATH 生效。程式會自動從 Windows Registry 尋找 FFmpeg，即使 PATH 尚未更新也能正常運作。

### Step 2：安裝 AI 套件（AI 模式才需要）

**方式 A（推薦）：** 開啟 GUI 後點選「安裝 AI 套件」按鈕，程式會自動偵測 NVIDIA 顯卡並安裝正確的版本。

**方式 B：** 執行資料夾內的批次檔：

```powershell
install_ai.bat
```

安裝項目：`torch` 2.13 以上（有 NVIDIA 顯卡時為 CUDA 13.0 版，需要較新的 NVIDIA 驅動）與 `numpy`。
不再需要 `realesrgan`、`basicsr`、`opencv-python`。模型權重第一次使用時下載到 `weights/`，並以 SHA-256 驗證。

## 使用方式

### 方式一：GUI 圖形介面（最簡單）

直接雙擊 `start.bat` 即可開啟圖形介面。

**介面功能說明：**

| 區塊 | 功能 |
|------|------|
| 處理模式 | 切換「單一影片」或「批次轉檔（整個資料夾）」 |
| 路徑設定 | 選擇輸入影片/資料夾與輸出位置 |
| 目標解析度 | 480p / 720p / 1080p / 1440p / 4k |
| 處理方式 | 快速 Lanczos 或 AI 超解析 |
| 包含子資料夾 | 批次模式下是否遞迴搜尋 |
| 安裝 AI 套件 | 一鍵安裝 Real-ESRGAN 所有依賴，自動選擇 CPU / CUDA 版本 |
| GPU 狀態列 | 啟動時自動偵測 GPU 與 PyTorch 版本，若有問題顯示修復按鈕 |
| 語系切換 | 標題列右上角按鈕，中英文即時切換 |
| 轉換進度 | 即時顯示整體與單一檔案的百分比、FPS、速度、剩餘時間 |
| 執行日誌 | 詳細記錄每個步驟的輸出 |

**進度面板說明：**

```
轉換進度
整體： ████████████░░░░░░░  60%   3 / 5 個檔案
       PITAZO_ENERO_12_2015.mp4
目前： ████████████████░░░  78%
       43 幀/秒   AI 處理中   剩餘 00:45
```

---

### 方式二：命令列 — 單一影片

```powershell
# 基本用法：640x480 → 1080p（快速模式）
python upscale.py input.mp4 --target 1080p

# 指定輸出檔名
python upscale.py input.mp4 output_hd.mp4 --target 1080p

# AI 超解析模式
python upscale.py input.mp4 --target 1080p --mode ai

# 放大到 4K
python upscale.py input.mp4 --target 4k --mode ai

# 自訂解析度
python upscale.py input.mp4 --target 1920x1080
```

**所有參數：**

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `input` | 必填 | 輸入影片路徑 |
| `output` | 自動產生 `_upscaled` | 輸出影片路徑 |
| `--target` | `1080p` | 目標解析度（480p / 720p / 1080p / 1440p / 4k / WxH） |
| `--mode` | `simple` | `simple`（Lanczos）或 `ai`（Real-ESRGAN） |
| `--model` | `RealESRGAN_x4plus` | AI 模型（ai 模式適用） |

---

### 方式三：命令列 — 批次轉檔

```powershell
# 資料夾內所有影片 → 1080p（輸出至 ./raw_videos/upscaled/）
python batch_upscale.py ./raw_videos --target 1080p

# 指定輸出資料夾
python batch_upscale.py ./raw_videos ./output --target 1080p

# AI 模式批次放大到 4K
python batch_upscale.py ./raw_videos ./output --mode ai --target 4k

# 包含子資料夾，跳過已存在的輸出檔
python batch_upscale.py ./raw_videos --recursive --skip-existing
```

**所有參數：**

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `input_dir` | 必填 | 輸入資料夾路徑 |
| `output_dir` | `input_dir/upscaled` | 輸出資料夾 |
| `--target` | `1080p` | 目標解析度 |
| `--mode` | `simple` | 處理方式 |
| `--model` | `RealESRGAN_x4plus` | AI 模型 |
| `--recursive` / `-r` | 否 | 搜尋子資料夾 |
| `--skip-existing` | 否 | 跳過已存在的輸出檔 |

批次處理結束後會在輸出資料夾產生 `batch_log.txt`，記錄每個檔案的成功/失敗狀態。

---

## 兩種處理方式比較

| | Simple（Lanczos） | AI（Real-ESRGAN） |
|---|---|---|
| 速度 | 秒～分鐘 | 分鐘～數小時 |
| 品質 | 畫面放大，邊緣稍銳利 | AI 補充真實紋理，細節明顯更好 |
| GPU | 不需要 | 選用（有 GPU 快很多） |
| 安裝 | 直接可用 | 需安裝 AI 套件 |
| 適合 | 快速預覽、大量批次 | 最終成品輸出 |

## AI 模型說明

| 模型 | 放大倍數 | 適合內容 |
|------|----------|----------|
| `RealESRGAN_x4plus` | 4× | 真實場景、人臉、自然景物（預設） |
| `RealESRGAN_x2plus` | 2× | 原始畫質較好、只需少量放大 |

---

## GPU 加速（NVIDIA 顯示卡）

### 自動安裝（推薦）

開啟 GUI 後點選「安裝 AI 套件」，程式會自動偵測 NVIDIA 顯卡，安裝 **CUDA 13.0** 版 PyTorch。

### 手動安裝

```powershell
pip install "torch>=2.13" --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

安裝後執行以下指令驗證：

```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
```

### GPU 狀態列

GUI 啟動時自動偵測並顯示：

| 顯示 | 說明 |
|------|------|
| 🟢 `GPU 就緒：RTX 5060   PyTorch 2.x.x+cu130` | 一切正常，AI 模式使用 GPU |
| 🔴 `警告：偵測到 NVIDIA GPU 但 PyTorch 是 CPU 版...` | 裝了 CPU 版，出現**一鍵修復**按鈕 |
| ⚫ `未偵測到 NVIDIA GPU` | 無 NVIDIA 顯卡，AI 模式使用 CPU |

### AI 模式處理管線

```
FFmpeg 解碼 ─pipe→ 讀取執行緒 → GPU 推論 → 寫入執行緒 ─pipe→ FFmpeg 編碼
```

| 優化 | 說明 |
|------|------|
| 記憶體串流 | 影格不寫入磁碟：暫存空間為 0，記憶體用量與影片長度無關 |
| 重複影格略過 | 完全相同的連續影格只推論一次 |
| GPU 端前後處理 | 正規化、縮放到目標尺寸、轉回 8-bit 都在 GPU 完成 |
| VRAM 自動 Tile | 實測模型的 VRAM 用量後決定分塊大小，避免溢出到共享記憶體 |
| FP16 + channels_last | GPU 模式自動啟用 |
| NVENC 硬體編碼 | 先試編碼一幀確認可用，否則改用 libx264 |

RTX 5060（8 GB）實測：

| 測試（2～5 秒片段） | 重構前 | 重構後 | 暫存磁碟（前→後） |
|---|---|---|---|
| AI x2，360p→720p | 49.1 s | 25.9 s | 96 MB → 0 |
| AI x4，360p→1440p | 172.1 s | 83.8 s | 344 MB → 0 |
| AI x2，720p→1440p | 99.3 s | 69.2 s | 217 MB → 0 |
| AI x4，720p→4K（2 s） | 317 s 後失敗 | 137.4 s | — → 0 |

720p→4K 若指定 `--model RealESRGAN_x2plus`，同一片段只需約 41 s（細節略少於 x4plus）。

## 輸出規格

- 影片編碼：H.264 `yuv420p`。AI 模式有 NVIDIA GPU 時用 h264_nvenc，否則與 Lanczos 模式一樣用 libx264（CRF 18）
- 解析度：預設值（480p～4k）**維持原始長寬比**，縮放到框內（直式影片自動轉向）；自訂 `WxH` 則照指定值，須為偶數且介於 16～7680
- MP4/MOV 結構：moov atom 置於檔頭（`-movflags +faststart`）
- 音訊：容器支援時直接複製，否則轉為 AAC（AVI 為 MP3）
- 容器格式：與輸入相同；`.webm`、`.wmv`、`.mpg` 無法放 H.264，改輸出 `.mp4`
- 安全寫入：先寫到暫存檔，成功才改名；失敗不會破壞既有檔案，且拒絕「輸出＝輸入」
- 批次模式：子資料夾結構會對應到輸出資料夾，同名檔案自動區分

## 強制刪除被鎖住的檔案

使用 `force_delete.bat`（實際邏輯由 `force_delete.ps1` 執行）：雙擊後在視窗中選擇檔案（`Ctrl` 多選），也可以把檔案拖曳到 bat 上。

> ⚠️ Windows 批次檔的限制：檔名含 `&`、`^` 等符號且沒有空格時，**不要用拖曳**（cmd 會把檔名的一部分當指令執行），請改用雙擊選檔。

程式會：
1. 只找出本工具的 `upscale.py` 程序、其 FFmpeg 子程序，以及正在使用所選檔案的 FFmpeg
2. 列出將停止的程序與將刪除的檔案，**輸入 `y` 才執行**（不接受資料夾）
3. 刪除最多重試 5 次；仍失敗時詢問是否排程下次重開機刪除（需系統管理員）

## 疑難排解

**`ffmpeg not found` 錯誤**
→ 程式會自動從 Windows Registry 搜尋 FFmpeg 路徑，通常不需手動設定 PATH。若仍出現此錯誤，請重新安裝 FFmpeg。

**`AI dependencies not installed`**
→ 尚未安裝 AI 套件，點選 GUI 內「安裝 AI 套件」或執行 `install_ai.bat`。

**AI 模式 CPU 和 GPU 都吃很兇，但 GPU 只有 5% 以下**
→ PyTorch 裝的是 CPU 版，AI 推論完全跑在 CPU。GUI 啟動時的 GPU 狀態列若顯示紅色警告，點選**一鍵修復**重新安裝 CUDA 版本。或手動執行：
```powershell
pip install "torch>=2.13" --index-url https://download.pytorch.org/whl/cu130 --force-reinstall
```
安裝完重啟程式，GPU 使用率應明顯上升。

**AI 模式跑很慢（無 GPU）**
→ 沒有 GPU 時每幀約需 5～30 秒，長影片需耐心等候；可先用快速模式測試流程。

**記憶體不足（OOM）**
→ 程式會依可用 VRAM 自動分塊，記憶體不足時自動改用更小的分塊重試。請先關閉其他佔用 GPU 的程式。

**GUI 無法開啟**
→ 確認 Python 已安裝並加入 PATH；或在終端機直接執行 `python launcher.py`。

**輸出檔案無法播放**
→ 確認轉換有正常完成（不要在轉換中途讀取輸出檔）。程式已加入 `-movflags +faststart` 與失敗自動清理，正常完成的檔案可在所有主流播放器播放。

**檔案被程式鎖住無法刪除**
→ 使用 `force_delete.bat` 強制解鎖並刪除（見上方說明）。

---

## 測試

```powershell
python -m pytest test_upscale.py -q
```

共 107 個測試。整合測試會自動產生測試短片；沒有 FFmpeg 或 torch 時相關測試會略過。涵蓋解析度計算、FFmpeg 探索、串流管線、分塊、權重驗證、資料安全與參數注入回歸測試、端到端 AI 管線。

## 檔案結構

```
video-upscaler/
├── start.bat           # 雙擊開啟 GUI（一般使用者入口）
├── launcher.py         # GUI 圖形介面
├── upscale.py          # 單一影片命令列工具
├── batch_upscale.py    # 批次轉檔命令列工具
├── ai_engine.py        # Real-ESRGAN 網路、權重驗證、串流管線
├── ffmpeg_utils.py     # FFmpeg 探索、輸入限制、探測、安全寫入
├── upscaler_common.py  # 共用常數、批次規劃、套件安裝步驟
├── requirements.txt    # AI 模式相依套件
├── test_upscale.py     # 單元與整合測試
├── force_delete.bat    # 強制刪除啟動器
├── force_delete.ps1    # 強制刪除邏輯
├── install_ai.bat      # AI 套件安裝（命令列版）
├── README.md           # 說明文件（繁體中文）
└── README.en.md        # 說明文件（English）
```
