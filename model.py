import tensorflow as tf
from keras.layers import GlobalAveragePooling2D, Dense, Input
from keras.models import Model
from data_loader import VOC_CLASSES

def build_detection_model(input_shape=(224, 224, 3)):
    # 載入預訓練的 MobileNetV2 進行遷移學習
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False, # 不包含頂部分類層，因是做物件偵測
        weights='imagenet' # imagenet 預訓練權重
    )
    # 凍結骨幹網絡的權重
    base_model.trainable = False

    # 直接使用 base_model 的輸入當成 input
    inputs = base_model.input

    # 從 base_model 的輸出開始連接我們自己的層 ( 物件偵測 --> bbox 跟 分類 )
    x = base_model.output
    x = GlobalAveragePooling2D()(x)

    # 邊界框回歸頭
    bbox_output = Dense(4, activation='sigmoid', name='bbox_head')(x)

    # 類別分類頭
    num_classes = len(VOC_CLASSES)
    class_output = Dense(num_classes, activation='softmax', name='class_head')(x)

    # 創建一個新的 Model，它的輸入是 base_model 的輸入，輸出是我們自己設定的物件偵測輸出
    model = Model(inputs=inputs, outputs=[bbox_output, class_output])

    return model