# MobileNetV2 物件偵測模型的量化感知訓練

本練習使用 TensorFlow 2.12 實作 MobileNetV2 物件偵測模型的量化流程。

核心流程：**浮點模型訓練** -> **量化感知訓練 (QAT)** -> **轉換為 uint8 TFLite 模型**。

---

*   **環境**: TensorFlow 2.12 + Conda (確保相容性與穩定性)
*   **模型**: MobileNetV2 (遷移學習)
*   **資料集**: PASCAL VOC 2012 (from Kaggle)
*   **核心技術**: 量化感知訓練 (`tensorflow-model-optimization`)

---

## 執行步驟

### 1. 建立環境

```bash
# 建立並啟用 Conda 環境
mamba create -n tf_mobilenet python=3.10 -y
mamba activate tf_mobilenet

# 安裝核心依賴
mamba install -c nvidia -c conda-forge "tensorflow-gpu=2.12.*" "cudatoolkit=11.8.*" matplotlib opencv lxml tqdm -y
pip install "tensorflow-model-optimization==0.7.5"
```

### 2. 準備資料

```bash
# 設定 Kaggle API (請先備妥 kaggle.json)
pip install kaggle
# mkdir -p ~/.kaggle && mv /path/to/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

# 下載、解壓縮並自動整理資料集
kaggle datasets download -d gopalbhattrai/pascal-voc-2012-dataset
unzip pascal-voc-2012-dataset.zip
chmod +x organize_voc_data.sh
./organize_voc_data.sh
```

### 3. 訓練與轉換

```bash
# 建立輸出目錄
mkdir -p models logs

# 依序執行完整流程
python train_float.py         # 1. 浮點訓練
python train_qat.py           # 2. 量化感知訓練
python convert_to_tflite.py   # 3. 轉換為 TFLite (uint8)
python inference.py           # 4. 執行推論
```
推論結果將會儲存為 `output.jpg`。

---

## 專案結構

```
.
├── data_loader.py          # 資料載入
├── model.py                # 模型定義
├── train_float.py          # 浮點訓練
├── train_qat.py            # 量化感知訓練
├── convert_to_tflite.py    # TFLite 轉換
├── inference.py            # 推論腳本
├── organize_voc_data.sh    # 資料整理腳本
├── models/                 # 儲存訓練好的模型
└── output.jpg              # 推論結果範例
```
