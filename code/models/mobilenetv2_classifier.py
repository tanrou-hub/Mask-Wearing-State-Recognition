# 导入必要的包
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from imutils import paths
import matplotlib.pyplot as plt
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.optimizers.schedules import ExponentialDecay
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

# 初始化超参数
INIT_LR = 1e-4
EPOCHS = 20
BS = 32

DIRECTORY = "dataset"
CATEGORIES = ["mask_correct", "mask_chin", "mask_mouth_chin", "mask_nose_mouth", "no_mask"]

# 加载并预处理图像数据
print("[INFO] 正在加载图像...")
data = []
labels = []

for category in CATEGORIES:
    path = os.path.join(DIRECTORY, category)
    for img in os.listdir(path):
        img_path = os.path.join(path, img)
        image = load_img(img_path, target_size=(224, 224))
        image = img_to_array(image)
        image = preprocess_input(image)

        data.append(image)
        labels.append(category)

# 标签整数编码
le = LabelEncoder()
labels_encoded = le.fit_transform(labels)

# 划分训练/测试集（stratify 使用整数编码）
(trainX, testX, trainY_idx, testY_idx) = train_test_split(
    data, labels_encoded,
    test_size=0.20,
    stratify=labels_encoded,
    random_state=42)

trainX = np.array(trainX, dtype="float32")
testX = np.array(testX, dtype="float32")

# 只做一次 one-hot 编码
trainY = to_categorical(trainY_idx, num_classes=5)
testY = to_categorical(testY_idx, num_classes=5)

# 数据增强器
aug = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest")

# 构建模型
baseModel = MobileNetV2(weights="imagenet", include_top=False,
    input_tensor=Input(shape=(224, 224, 3)))

headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(7, 7))(headModel)
headModel = Flatten(name="flatten")(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(5, activation="softmax")(headModel)  # 五分类

model = Model(inputs=baseModel.input, outputs=headModel)

# 冻结预训练模型的层
for layer in baseModel.layers:
    layer.trainable = False

# 编译模型
print("[INFO] 正在编译模型...")
lr_schedule = ExponentialDecay(
    initial_learning_rate=INIT_LR,
    decay_steps=EPOCHS * BS,
    decay_rate=0.9
)
opt = Adam(learning_rate=lr_schedule)
model.compile(loss="categorical_crossentropy", optimizer=opt,
    metrics=["accuracy"])

# 训练模型
print("[INFO] 正在训练模型...")
H = model.fit(
    aug.flow(trainX, trainY, batch_size=BS),
    steps_per_epoch=len(trainX) // BS,
    validation_data=(testX, testY),
    validation_steps=len(testX) // BS,
    epochs=EPOCHS)

# 测试集预测
print("[INFO] 正在评估模型...")
predIdxs = model.predict(testX, batch_size=BS)
predIdxs = np.argmax(predIdxs, axis=1)

# 打印分类报告
print(classification_report(testY.argmax(axis=1), predIdxs,
    target_names=le.classes_))

# 保存模型
print("[INFO] 正在保存模型...")
model.save("MobileNetV2.h5")

# 可视化训练结果
N = EPOCHS
plt.style.use("ggplot")
plt.figure()
plt.plot(np.arange(0, N), H.history["loss"], label="train_loss")
plt.plot(np.arange(0, N), H.history["val_loss"], label="val_loss")
plt.plot(np.arange(0, N), H.history["accuracy"], label="train_acc")
plt.plot(np.arange(0, N), H.history["val_accuracy"], label="val_acc")
plt.title("Training Loss and Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Loss/Accuracy")
plt.legend(loc="lower left")
plt.savefig("MobileNetV2.png")