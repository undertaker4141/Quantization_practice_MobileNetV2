import tensorflow as tf
import numpy as np
import cv2
import time
from data_loader import VOC_CLASSES

# --- 設定參數 ---
MODEL_PATH = 'models/mobilenet_detect_uint8.tflite'
IMAGE_PATH = 'VOCdevkit/VOC2012/JPEGImages/2008_000031.jpg'
CONFIDENCE_THRESHOLD = 0.5

# --- 載入 TFLite 模型並分配張量 ---
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

# --- 取得輸入和輸出張量的詳細資訊 ---
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# --- 準備輸入影像 ---
img = cv2.imread(IMAGE_PATH)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

input_shape = input_details[0]['shape']
h, w = input_shape[1], input_shape[2]
img_resized = cv2.resize(img_rgb, (w, h))
input_data = np.expand_dims(img_resized, axis=0)
if input_details[0]['dtype'] == np.uint8:
    input_data = input_data.astype(np.uint8)

# --- 執行推論 ---
interpreter.set_tensor(input_details[0]['index'], input_data)

start_time = time.time()
interpreter.invoke()
end_time = time.time()

# 根據 Keras 模型的輸出順序直接獲取張量
# outputs=[bbox_output, class_output] -> 0: bbox, 1: class
bbox_output_detail = output_details[0]
class_output_detail = output_details[1]

raw_bbox_output = interpreter.get_tensor(bbox_output_detail['index'])
raw_class_output = interpreter.get_tensor(class_output_detail['index'])

# --- 对输出进行反量化 ---
# 获取 class head 的反量化参数
class_scale, class_zero_point = class_output_detail['quantization']
class_output_float = class_scale * (raw_class_output.astype(np.float32) - class_zero_point)

# 获取 bbox head 的反量化参数
bbox_scale, bbox_zero_point = bbox_output_detail['quantization']
bbox_output_float = bbox_scale * (raw_bbox_output.astype(np.float32) - bbox_zero_point)

# --- 後處理並視覺化 ---
pred_label_idx = np.argmax(class_output_float[0])
pred_confidence = class_output_float[0][pred_label_idx]
pred_class = VOC_CLASSES[pred_label_idx]

print(f"Inference time: {(end_time - start_time) * 1000:.2f} ms")
print(f"Prediction Class: {pred_class}")
print(f"Confidence: {pred_confidence:.4f}")

if pred_confidence > CONFIDENCE_THRESHOLD and pred_class != 'background':
    h_orig, w_orig, _ = img.shape
    box = bbox_output_float[0]
    
    if np.any(box < 0) or np.any(box > 1):
        print("Warning: Bounding box coordinates are out of [0, 1] range. Check model training.")
    else:
        ymin = int(box[0] * h_orig)
        xmin = int(box[1] * w_orig)
        ymax = int(box[2] * h_orig)
        xmax = int(box[3] * w_orig)

        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        label_text = f'{pred_class}: {pred_confidence:.2f}'
        cv2.putText(img, label_text, (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        print("Bounding box drawn.")
else:
    print(f"Prediction ignored. Confidence ({pred_confidence:.2f}) is below threshold ({CONFIDENCE_THRESHOLD}) or class is 'background'.")

cv2.imwrite('output.jpg', img)
print("Result saved to output.jpg")