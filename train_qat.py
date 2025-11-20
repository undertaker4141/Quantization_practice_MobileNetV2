import tensorflow as tf
import tensorflow_model_optimization as tfmot
from data_loader import get_dataset

# --- 設定參數 ---
DATA_DIR = 'VOCdevkit/VOC2012'
BATCH_SIZE = 32
QAT_EPOCHS = 5
QAT_LEARNING_RATE = 1e-5

# --- 載入資料 ---
print("Loading datasets for QAT...")
train_dataset = get_dataset(DATA_DIR, 'train', BATCH_SIZE)
val_dataset = get_dataset(DATA_DIR, 'val', BATCH_SIZE)

# --- 載入浮點模型並應用 QAT ---
print("Loading floating-point model...")

base_model = tf.keras.models.load_model('models/float_model.h5')
print("Model loaded successfully.")

# 使用 QAT API
quantize_model = tfmot.quantization.keras.quantize_model
qat_model = quantize_model(base_model)

# 編譯 QAT 模型
qat_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=QAT_LEARNING_RATE),
    # 使用 TFMOT 重命名後的新層名作為鍵值
    loss={
        'quant_bbox_head': 'mse',
        'quant_class_head': 'sparse_categorical_crossentropy'
    },
    metrics={
        'quant_class_head': 'accuracy'
    }
)

# --- 開始 QAT 微調 ---
print("Starting Quantization-Aware Training...")
history = qat_model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=QAT_EPOCHS,
    callbacks=[
        tf.keras.callbacks.TensorBoard(log_dir='./logs/qat')
    ]
)

print("QAT finished.")
# 保存 QAT 模型
qat_model.save('models/qat_model.h5')