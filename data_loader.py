import tensorflow as tf
import os
import xml.etree.ElementTree as ET
import numpy as np

# PASCAL VOC 的 20 個類別 + 1 個背景類別
VOC_CLASSES = [
    'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
    'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse',
    'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train',
    'tvmonitor'
]

# 創建一個類別名稱到索引的映射
CLASS_MAP = {name: idx for idx, name in enumerate(VOC_CLASSES)}

def parse_xml_annotation(xml_path):
    """解析 PASCAL VOC 的 XML 標註檔"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    boxes = []
    labels = []
    
    for obj in root.findall('object'):
        # 排除困難或被截斷的物件
        difficult = int(obj.find('difficult').text)
        truncated = int(obj.find('truncated').text)
        if difficult or truncated:
            continue

        label_name = obj.find('name').text
        labels.append(CLASS_MAP[label_name])
        
        bbox = obj.find('bndbox')
        xmin = float(bbox.find('xmin').text)
        ymin = float(bbox.find('ymin').text)
        xmax = float(bbox.find('xmax').text)
        ymax = float(bbox.find('ymax').text)
        boxes.append([xmin, ymin, xmax, ymax])
        
    return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int32)

def load_and_preprocess_image(image_path, boxes, labels, target_size=(224, 224)):
    """載入並預處理影像和邊界框"""
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    original_shape = tf.shape(image)
    
    # 影像歸一化
    image = tf.image.resize(image, target_size)
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)

    # 調整邊界框座標
    h_ratio = target_size[0] / tf.cast(original_shape[0], tf.float32)
    w_ratio = target_size[1] / tf.cast(original_shape[1], tf.float32)
    
    # [xmin, ymin, xmax, ymax] -> [ymin, xmin, ymax, xmax] for tf.image
    boxes_tf = tf.cast(boxes, tf.float32)
    y1 = boxes_tf[:, 1:2] * h_ratio
    x1 = boxes_tf[:, 0:1] * w_ratio
    y2 = boxes_tf[:, 3:4] * h_ratio
    x2 = boxes_tf[:, 2:3] * w_ratio
    
    # 為了簡化，只取第一個物件進行訓練 ( PASCAL VOC 中有些會有同一影像多物件，只取第一個該圖像最明顯物件進行偵測 )
    # 完整的物件偵測可能會需要更複雜的標籤格式，為了簡化量化流程與複雜度，我這邊只實作單物件偵測
    if tf.shape(boxes)[0] > 0:
        box = tf.concat([y1[0], x1[0], y2[0], x2[0]], axis=0) / target_size[0] # 正規化到 0-1
        label = labels[0]
    else:
        # 如果影像中沒有物件，使用一個假的標籤
        box = tf.zeros((4,), dtype=tf.float32)
        label = 0 # background

    return image, (box, label)

def get_dataset(data_dir, split='train', batch_size=32):
    """創建 tf.data.Dataset"""
    img_dir = os.path.join(data_dir, 'JPEGImages')
    anno_dir = os.path.join(data_dir, 'Annotations')
    split_file = os.path.join(data_dir, 'ImageSets', 'Main', f'{split}.txt')
    
    with open(split_file, 'r') as f:
        image_ids = [line.strip() for line in f.readlines()]
        
    image_paths = [os.path.join(img_dir, f'{img_id}.jpg') for img_id in image_ids]
    anno_paths = [os.path.join(anno_dir, f'{img_id}.xml') for img_id in image_ids]

    # 創建一個 Dataset 物件
    path_ds = tf.data.Dataset.from_tensor_slices((image_paths, anno_paths))
    
    def generator():
        for img_path, anno_path in zip(image_paths, anno_paths):
            boxes, labels = parse_xml_annotation(anno_path)
            # 跳過沒有物件的影像
            if len(labels) > 0:
                yield img_path, boxes, labels

    # 使用 from_generator 處理變長資料
    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(), dtype=tf.string),
            tf.TensorSpec(shape=(None, 4), dtype=tf.float32),
            tf.TensorSpec(shape=(None,), dtype=tf.int32)
        )
    )

    dataset = dataset.map(
        lambda img_path, boxes, labels: load_and_preprocess_image(img_path, boxes, labels),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    if split == 'train':
        dataset = dataset.shuffle(buffer_size=1000)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return dataset