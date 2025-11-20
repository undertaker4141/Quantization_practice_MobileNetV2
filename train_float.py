import tensorflow as tf
from model import build_detection_model
from data_loader import get_dataset

# --- 設定參數 ---
DATA_DIR = 'VOCdevkit/VOC2012'
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-3

# --- 載入資料 ---
print("Loading datasets...")
train_dataset = get_dataset(DATA_DIR, 'train', BATCH_SIZE)
val_dataset = get_dataset(DATA_DIR, 'val', BATCH_SIZE)
print("Datasets loaded.")

# --- 建立並編譯模型 ---
model = build_detection_model()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss={
        'bbox_head': 'mse', # 這裡使用均方誤差來回歸邊界框
        'class_head': 'sparse_categorical_crossentropy'
    },
    metrics={
        'class_head': 'accuracy'
    }
)
model.summary()

# --- 開始訓練 ---
print("Starting floating-point training...")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=[
        tf.keras.callbacks.TensorBoard(log_dir='./logs/float'),
        tf.keras.callbacks.ModelCheckpoint(
            'models/float_model_temp.h5',
            save_best_only=True,
            monitor='val_loss'
        )
    ]
)

print("Floating-point training finished.")
# 保存最後的模型
model.save('models/float_model.h5')