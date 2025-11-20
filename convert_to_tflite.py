import tensorflow as tf
import tensorflow_model_optimization as tfmot

# 創建一個包含了所有 TFMOT 自定義對象的 scope
quantize_scope = tfmot.quantization.keras.quantize_scope

# 在 scope 內加載模型
with quantize_scope():
    qat_model = tf.keras.models.load_model('models/qat_model.h5')

# 創建 TFLiteConverter
converter = tf.lite.TFLiteConverter.from_keras_model(qat_model)

# 設定最佳化選項，這會啟用 uint8 量化
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# 轉換時，TFLiteConverter 會需要一個代表性的數據集來確定量化參數（min/max ranges)
# 從 data_loader 中獲取一小部分數據
from data_loader import get_dataset

def representative_dataset_gen():
    # 取一個 batch 的數據
    for image, _ in get_dataset('VOCdevkit/VOC2012', 'val', batch_size=1).take(1):
        yield [image]

converter.representative_dataset = representative_dataset_gen
# 確保轉換器強制使用整數（uint8）量化
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.uint8


# 進行轉換
tflite_quant_model = converter.convert()

# 保存 TFLite 模型
with open('models/mobilenet_detect_uint8.tflite', 'wb') as f:
    f.write(tflite_quant_model)

print("Successfully converted QAT model to uint8 TFLite model.")
print("Saved to models/mobilenet_detect_uint8.tflite")