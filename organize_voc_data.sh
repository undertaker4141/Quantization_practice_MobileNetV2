#!/bin/bash

# 如果任何指令失敗，立即停止
set -e

echo ">>> 1. 建立最終目標目錄..."
mkdir -p VOCdevkit/VOC2012

echo ">>> 2. 使用 rsync 從深層路徑合併 train_val 內容 (這會建立初始目錄)..."
rsync -av --progress VOC2012_train_val/VOC2012_train_val/ VOCdevkit/VOC2012/

echo ">>> 3. 使用 rsync 從深層路徑合併 test 內容 (這會合併到現有目錄)..."
rsync -av --progress VOC2012_test/VOC2012_test/ VOCdevkit/VOC2012/

echo ">>> 4. 清理所有不再需要的原始資料夾..."
rm -rf VOC2012_train_val/
rm -rf VOC2012_test/

echo ">>> 資料整理完成！"
echo ">>> 驗證最終結構："
ls -F VOCdevkit/VOC2012/