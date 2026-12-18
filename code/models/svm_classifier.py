import os
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import pywt

# 1. 参数设置
DATA_DIR = "dataset"  # 数据集路径
CLASSES = ["mask_correct", "mask_chin", "mask_mouth_chin", "mask_nose_mouth", "no_mask"]  # 类别名称
IMG_SIZE = (128, 128)  # 统一图像尺寸
SAVE_MODEL_PATH = "mask_svm_model.pkl"  # 模型保存路径


# 2. 图像预处理与特征提取
def preprocess_image(image_path):
    """读取图像并预处理"""
    img = cv2.imread(image_path)
    img = cv2.resize(img, IMG_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 直方图均衡化（增强对比度）
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return gray


def extract_features(image, hog_params, lbp_params):
    """提取 HOG + LBP 特征"""
    hog_feat = hog(image,
                   orientations=hog_params['orientations'],
                   pixels_per_cell=hog_params['pixels_per_cell'],
                   cells_per_block=hog_params['cells_per_block'],
                   visualize=False)

    lbp = local_binary_pattern(image,
                               P=lbp_params['P'],
                               R=lbp_params['R'],
                               method=lbp_params['method'])
    lbp_hist, _ = np.histogram(lbp, bins=lbp_params['bins'], range=(0, lbp_params['bins']))
    return np.concatenate([hog_feat, lbp_hist])


def load_dataset(hog_params, lbp_params):
    X, y = [], []
    for class_idx, class_name in enumerate(CLASSES):
        class_dir = os.path.join(DATA_DIR, class_name)
        for img_file in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_file)
            try:
                img = preprocess_image(img_path)
                features = extract_features(img, hog_params, lbp_params)
                X.append(features)
                y.append(class_idx)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
    return np.array(X), np.array(y)



# 3. 主流程
if __name__ == "__main__":
    # 加载数据
    # 加载数据
    print("Loading dataset and extracting features...")
    hog_params = {'orientations': 9, 'pixels_per_cell': (16, 16), 'cells_per_block': (2, 2)}
    lbp_params = {'P': 16, 'R': 2, 'method': 'uniform', 'bins': 20}
    X, y = load_dataset(hog_params, lbp_params)

    print(f"Loaded {len(X)} samples with {X.shape[1]} features each.")

    # 划分训练集和测试集（8:2）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 特征标准化（SVM对尺度敏感）
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 可选：PCA降维（加速训练）
    pca = PCA(n_components=0.95)  # 保留95%方差
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)
    print(f"After PCA: {X_train.shape[1]} features retained.")

    # 训练SVM模型（RBF核）
    print("Training SVM...")
    svm = SVC(
        kernel='rbf',
        C=10,  # 正则化参数
        gamma='scale',  # 核函数系数
        class_weight='balanced',  # 平衡类别权重
        decision_function_shape='ovr'  # 五分类策略
    )
    svm.fit(X_train, y_train)

    # 评估模型
    y_pred = svm.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASSES))

    # 混淆矩阵可视化
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

import joblib

# 保存完整推理管道（包含PCA和标准化器）
joblib.dump(
    {
        'model': svm,
        'scaler': scaler,
        'pca': pca,
        'classes': CLASSES,
        'hog_params': {'orientations':9, 'pixels_per_cell':(16,16), 'cells_per_block':(2,2)},
        'lbp_params': {'P':16, 'R':2, 'method':'uniform', 'bins':20},
    },
    'SVM.pkl'
)