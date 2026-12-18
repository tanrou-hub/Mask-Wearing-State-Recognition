# -*- coding: utf-8 -*-
"""
Direction B: reproducible three-seed experiments for mask-wearing classification.

Run this file from the project root with: python code/run_experiments.py
The project root is resolved automatically. The script does NOT modify source images.

Experiments:
1) SVM baseline with three feature conditions: HOG, LBP, HOG+LBP.
2) MLP on HOG+LBP features.
3) Frozen ImageNet MobileNetV2 feature extractor + trainable classifier head.
4) Frozen ImageNet MobileNetV2 feature extractor + trainable CBAM + classifier head.

Each method is repeated with seeds 42, 123, 2025.
The same sampled image set is used for all methods. For each seed, all methods
share exactly the same train/validation/test split.

CPU-friendly design:
- At most 5,000 images are sampled by default.
- HOG/LBP features are cached once.
- MobileNetV2 convolutional feature maps are extracted once and cached.
- Only MLP / SVM / CNN heads are repeatedly trained.
- The MobileNetV2 backbone remains frozen, matching the transfer-learning
  approach in the original project.

Run from the repository root:
    python code/run_experiments.py --quick
    python code/run_experiments.py

Full outputs are written to results_seed_runs/.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import argparse
import csv
import json
import random
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from skimage.feature import hog, local_binary_pattern
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

import tensorflow as tf


# ----------------------- Project configuration -----------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"

# Also support placing this file directly beside the five class folders.
CLASSES = [
    "mask_correct",
    "mask_chin",
    "mask_mouth_chin",
    "mask_nose_mouth",
    "no_mask",
]
CLASS_CN = {
    "mask_correct": "正确佩戴",
    "mask_chin": "只遮下巴",
    "mask_mouth_chin": "嘴巴与下巴",
    "mask_nose_mouth": "鼻子与嘴巴",
    "no_mask": "未佩戴",
}
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_SEEDS = [42, 123, 2025]
SAMPLE_SEED = 2026
MAX_IMAGES = 5000             # CPU-friendly total sample; 70% used for training
IMAGE_SIZE = 128              # 128x128 keeps CPU feature extraction manageable
CNN_BATCH_SIZE = 16
CNN_EPOCHS = 12
MLP_EPOCHS = 30

OUT_DIR = ROOT / "results_seed_runs"
CACHE_DIR = OUT_DIR / "cache"
FEATURE_DIR = OUT_DIR / "features"
MODEL_DIR = OUT_DIR / "models"
METRIC_DIR = OUT_DIR / "metrics"
FIGURE_DIR = OUT_DIR / "figures"
LOG_DIR = OUT_DIR / "logs"

for folder in [OUT_DIR, CACHE_DIR, FEATURE_DIR, MODEL_DIR, METRIC_DIR, FIGURE_DIR, LOG_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ----------------------- Reproducibility -----------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def configure_cpu():
    # TensorFlow will use CPU if no supported GPU is available.
    try:
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            print("[INFO] No TensorFlow GPU detected. Running on CPU.")
    except Exception:
        pass

    # Avoid excessive thread creation on ordinary desktop CPUs.
    try:
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except Exception:
        pass


# ----------------------- Dataset discovery and sampling -----------------------

def resolve_data_dir():
    if all((DATA_DIR / c).is_dir() for c in CLASSES):
        return DATA_DIR

    # Alternative layout: the five class folders sit beside this script.
    if all((ROOT / c).is_dir() for c in CLASSES):
        return ROOT

    missing = [c for c in CLASSES if not (DATA_DIR / c).is_dir()]
    raise FileNotFoundError(
        "Could not find the five class folders. Expected:\n"
        f"{DATA_DIR}\\mask_correct, mask_chin, mask_mouth_chin, "
        "mask_nose_mouth, no_mask\n"
        "Put this .py file in the project root beside the dataset folder."
    )


def discover_and_sample(max_images):
    data_dir = resolve_data_dir()
    all_by_class = {}

    for cls in CLASSES:
        folder = data_dir / cls
        files = sorted(
            p.resolve() for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise RuntimeError(f"No image files found in: {folder}")
        all_by_class[cls] = files
        print(f"[DATA] {cls:20s}: {len(files):,} files")

    total_available = sum(len(v) for v in all_by_class.values())
    target_total = min(int(max_images), total_available)
    if target_total < 100:
        raise RuntimeError("Too few images found. Please check the dataset folders.")

    # Proportional stratified sampling preserves the original class distribution.
    counts = np.array([len(all_by_class[c]) for c in CLASSES], dtype=float)
    raw = counts / counts.sum() * target_total
    alloc = np.floor(raw).astype(int)
    for idx in np.argsort(-(raw - alloc))[:target_total - int(alloc.sum())]:
        alloc[idx] += 1

    rng = np.random.default_rng(SAMPLE_SEED)
    paths, labels = [], []

    for i, cls in enumerate(CLASSES):
        n = int(alloc[i])
        candidates = all_by_class[cls]
        if n > len(candidates):
            raise RuntimeError(f"Requested too many samples from {cls}.")
        chosen_idx = rng.choice(len(candidates), size=n, replace=False)
        for j in chosen_idx:
            paths.append(str(candidates[int(j)]))
            labels.append(CLASS_TO_ID[cls])

    order = rng.permutation(len(paths))
    paths = np.asarray(paths, dtype=str)[order]
    labels = np.asarray(labels, dtype=np.int32)[order]

    manifest = pd.DataFrame({
        "path": paths,
        "label_id": labels,
        "label": [CLASSES[i] for i in labels],
        "label_cn": [CLASS_CN[CLASSES[i]] for i in labels],
    })
    manifest.to_csv(OUT_DIR / "sample_manifest.csv", index=False, encoding="utf-8-sig")

    print(f"[DATA] Total available: {total_available:,}")
    print(f"[DATA] Fixed stratified sample: {len(paths):,}")
    print("[DATA] Sample class counts:")
    print(manifest["label"].value_counts().reindex(CLASSES).to_string())
    print("[DATA] Original images were not changed.")
    return paths, labels


def split_indices(labels, seed, paths=None):
    indices = np.arange(len(labels))
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=seed,
        stratify=labels,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=seed + 1000,
        stratify=labels[temp_idx],
    )

    # Defensive leakage check.
    assert set(train_idx).isdisjoint(set(val_idx))
    assert set(train_idx).isdisjoint(set(test_idx))
    assert set(val_idx).isdisjoint(set(test_idx))

    # Save the exact split for reproducibility and later audit.
    if paths is not None:
        split_name = np.full(len(labels), "unused", dtype=object)
        split_name[train_idx] = "train"
        split_name[val_idx] = "validation"
        split_name[test_idx] = "test"
        split_df = pd.DataFrame({
            "path": paths,
            "label": [CLASSES[int(i)] for i in labels],
            "split": split_name,
            "seed": int(seed),
        })
        split_df.to_csv(
            OUT_DIR / f"split_seed_{seed}.csv",
            index=False,
            encoding="utf-8-sig",
        )
    return train_idx, val_idx, test_idx


# ----------------------- HOG / LBP feature cache -----------------------

def read_image_unicode(path, flags=cv2.IMREAD_COLOR):
    """Read an image from a Unicode path (including Chinese Windows paths)."""
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, flags)
    except (OSError, ValueError):
        return None


def extract_hog_lbp(path):
    # cv2.imread may fail on non-ASCII Windows paths; imdecode + fromfile is safer.
    image = read_image_unicode(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image (file may be damaged or unsupported): {path}")

    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    hog_feature = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    ).astype(np.float32)

    lbp_image = local_binary_pattern(gray, P=16, R=2, method="uniform")
    lbp_hist, _ = np.histogram(
        lbp_image,
        bins=20,
        range=(0, 20),
    )
    lbp_feature = lbp_hist.astype(np.float32)

    return hog_feature, lbp_feature


def get_handcrafted_features(paths):
    cache_file = CACHE_DIR / f"handcrafted_{len(paths)}_{IMAGE_SIZE}.npz"

    if cache_file.exists():
        try:
            cache = np.load(cache_file, allow_pickle=False)
            cached_paths = cache["paths"].astype(str)
            if np.array_equal(cached_paths, paths):
                print("[CACHE] Loading HOG/LBP feature cache.")
                return cache["hog"], cache["lbp"]
        except Exception:
            pass

    print("[FEATURE] Extracting HOG and LBP features. This is done once.")
    hog_rows, lbp_rows = [], []

    for i, path in enumerate(paths):
        h, l = extract_hog_lbp(path)
        hog_rows.append(h)
        lbp_rows.append(l)
        if (i + 1) % 500 == 0 or i + 1 == len(paths):
            print(f"  HOG/LBP: {i + 1}/{len(paths)}")

    hog_array = np.asarray(hog_rows, dtype=np.float32)
    lbp_array = np.asarray(lbp_rows, dtype=np.float32)
    np.savez_compressed(
        cache_file,
        paths=paths.astype(str),
        hog=hog_array,
        lbp=lbp_array,
    )
    return hog_array, lbp_array


# ----------------------- Frozen MobileNetV2 feature cache -----------------------

def load_rgb_batch(batch_paths):
    batch = []
    for path in batch_paths:
        image = read_image_unicode(path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image (file may be damaged or unsupported): {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
        batch.append(image.astype(np.float32))
    batch = np.asarray(batch, dtype=np.float32)
    return tf.keras.applications.mobilenet_v2.preprocess_input(batch)


def get_cnn_feature_maps(paths):
    cache_file = CACHE_DIR / f"mobilenetv2_maps_{len(paths)}_{IMAGE_SIZE}.npz"

    if cache_file.exists():
        try:
            cache = np.load(cache_file, allow_pickle=False)
            cached_paths = cache["paths"].astype(str)
            if np.array_equal(cached_paths, paths):
                print("[CACHE] Loading frozen MobileNetV2 feature maps.")
                return cache["features"].astype(np.float32)
        except Exception:
            pass

    print("[CNN] Loading ImageNet-pretrained MobileNetV2 backbone.")
    print("[CNN] The backbone is frozen; feature maps will be cached once.")
    try:
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
            include_top=False,
            weights="imagenet",
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not load ImageNet MobileNetV2 weights. "
            "Check internet access for the first download, then run again. "
            f"Original error: {exc}"
        )

    backbone.trainable = False
    features = []

    for start in range(0, len(paths), CNN_BATCH_SIZE):
        batch_paths = paths[start:start + CNN_BATCH_SIZE]
        batch = load_rgb_batch(batch_paths)
        fmap = backbone(batch, training=False).numpy()
        features.append(fmap.astype(np.float16))
        done = min(start + len(batch_paths), len(paths))
        if done % 256 == 0 or done == len(paths):
            print(f"  MobileNetV2 features: {done}/{len(paths)}")

    feature_array = np.concatenate(features, axis=0)
    np.savez_compressed(
        cache_file,
        paths=paths.astype(str),
        features=feature_array,
    )
    del backbone
    return feature_array.astype(np.float32)


# ----------------------- Metrics and saving -----------------------

def calculate_metrics(y_true, y_pred, model_name, condition, seed):
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    per_class_recall = {
        cls: float(report[cls]["recall"]) for cls in CLASSES
    }

    result = {
        "model": model_name,
        "condition": condition,
        "seed": int(seed),
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class_recall": per_class_recall,
    }
    return result


def save_run_outputs(result, y_true, y_pred, tag, history=None, model=None):
    json_path = METRIC_DIR / f"{tag}.json"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    image = ax.imshow(cm, cmap="GnBu")
    ax.set_xticks(range(len(CLASSES)), [CLASS_CN[c] for c in CLASSES], rotation=25, ha="right")
    ax.set_yticks(range(len(CLASSES)), [CLASS_CN[c] for c in CLASSES])
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(f"{tag} 混淆矩阵")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{tag}_confusion.png", dpi=180)
    plt.close(fig)

    if history is not None:
        hist = history.history
        pd.DataFrame(hist).to_csv(
            LOG_DIR / f"{tag}_history.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if model is not None:
        model.save_weights(MODEL_DIR / f"{tag}.weights.h5")


# ----------------------- SVM baseline: three feature conditions -----------------------

def run_svm_experiments(paths, labels, hog_features, lbp_features, seeds):
    records = []
    feature_conditions = {
        "HOG": hog_features,
        "LBP": lbp_features,
        "HOG+LBP": np.concatenate([hog_features, lbp_features], axis=1),
    }

    for seed in seeds:
        set_seed(seed)
        train_idx, val_idx, test_idx = split_indices(labels, seed, paths)

        for condition, features in feature_conditions.items():
            print(f"\n[SVM] condition={condition}, seed={seed}")

            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(
                    n_components=0.95,
                    svd_solver="auto",
                    random_state=seed,
                )),
                ("svm", SVC(
                    kernel="rbf",
                    C=10,
                    gamma="scale",
                    class_weight="balanced",
                    decision_function_shape="ovr",
                )),
            ])

            pipeline.fit(features[train_idx], labels[train_idx])
            pred = pipeline.predict(features[test_idx])

            tag = f"SVM_{condition.replace('+', '_')}_seed{seed}"
            result = calculate_metrics(
                labels[test_idx], pred, "SVM", condition, seed
            )
            save_run_outputs(result, labels[test_idx], pred, tag)
            joblib.dump(pipeline, MODEL_DIR / f"{tag}.joblib")

            records.append(result)
            print(
                f"[SVM RESULT] Accuracy={result['accuracy']:.4f}, "
                f"Macro-F1={result['macro_f1']:.4f}, "
                f"Balanced-Acc={result['balanced_accuracy']:.4f}"
            )
    return records


# ----------------------- MLP neural network on HOG+LBP -----------------------

def build_mlp_model(input_dim):
    inputs = tf.keras.Input(shape=(input_dim,))
    x = tf.keras.layers.Dense(256, activation="relu")(inputs)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    outputs = tf.keras.layers.Dense(
        len(CLASSES), activation="softmax"
    )(x)

    model = tf.keras.Model(inputs, outputs, name="MLP_HOG_LBP")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_mlp_experiments(paths, labels, hog_features, lbp_features, seeds):
    records = []
    features = np.concatenate([hog_features, lbp_features], axis=1)

    for seed in seeds:
        set_seed(seed)
        train_idx, val_idx, test_idx = split_indices(labels, seed, paths)
        print(f"\\n[MLP] HOG+LBP, seed={seed}")

        # Fit scaling only on the training split.
        scaler = StandardScaler()
        x_train = scaler.fit_transform(features[train_idx]).astype(np.float32)
        x_val = scaler.transform(features[val_idx]).astype(np.float32)
        x_test = scaler.transform(features[test_idx]).astype(np.float32)

        model = build_mlp_model(x_train.shape[1])
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-5,
            ),
        ]

        history = model.fit(
            x_train,
            labels[train_idx],
            validation_data=(x_val, labels[val_idx]),
            epochs=MLP_EPOCHS,
            batch_size=64,
            callbacks=callbacks,
            verbose=2,
        )

        probabilities = model.predict(x_test, batch_size=128, verbose=0)
        pred = np.argmax(probabilities, axis=1)

        tag = f"MLP_HOG_LBP_seed{seed}"
        result = calculate_metrics(
            labels[test_idx], pred, "MLP", "HOG+LBP", seed
        )
        save_run_outputs(
            result, labels[test_idx], pred, tag,
            history=history, model=model
        )
        records.append(result)

        print(
            f"[MLP RESULT] Accuracy={result['accuracy']:.4f}, "
            f"Macro-F1={result['macro_f1']:.4f}, "
            f"Balanced-Acc={result['balanced_accuracy']:.4f}"
        )
        del model
        tf.keras.backend.clear_session()

    return records

# ----------------------- CNN heads on cached MobileNetV2 maps -----------------------

def build_cnn_head(feature_shape, use_cbam=False):
    inputs = tf.keras.Input(shape=feature_shape)

    if use_cbam:
        channels = int(feature_shape[-1])
        hidden = max(channels // 8, 16)

        shared_1 = tf.keras.layers.Dense(
            hidden, activation="relu", use_bias=False
        )
        shared_2 = tf.keras.layers.Dense(channels, use_bias=False)

        avg_pool = tf.keras.layers.GlobalAveragePooling2D()(inputs)
        max_pool = tf.keras.layers.GlobalMaxPooling2D()(inputs)

        avg_out = shared_2(shared_1(avg_pool))
        max_out = shared_2(shared_1(max_pool))

        channel_att = tf.keras.layers.Add()([avg_out, max_out])
        channel_att = tf.keras.layers.Activation("sigmoid")(channel_att)
        channel_att = tf.keras.layers.Reshape((1, 1, channels))(channel_att)

        x = tf.keras.layers.Multiply()([inputs, channel_att])

        avg_spatial = tf.keras.layers.Lambda(
            lambda z: tf.reduce_mean(z, axis=-1, keepdims=True)
        )(x)
        max_spatial = tf.keras.layers.Lambda(
            lambda z: tf.reduce_max(z, axis=-1, keepdims=True)
        )(x)

        spatial = tf.keras.layers.Concatenate(axis=-1)(
            [avg_spatial, max_spatial]
        )
        spatial_att = tf.keras.layers.Conv2D(
            1, kernel_size=7, padding="same", activation="sigmoid",
            use_bias=False
        )(spatial)
        x = tf.keras.layers.Multiply()([x, spatial_att])
    else:
        x = inputs

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(
        len(CLASSES), activation="softmax"
    )(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_cnn_experiments(paths, labels, feature_maps, seeds, epochs):
    records = []
    feature_shape = tuple(feature_maps.shape[1:])

    for seed in seeds:
        train_idx, val_idx, test_idx = split_indices(labels, seed, paths)

        for use_cbam, model_name in [
            (False, "MobileNetV2"),
            (True, "MobileNetV2+CBAM"),
        ]:
            set_seed(seed)
            print(f"\n[CNN] model={model_name}, seed={seed}")

            model = build_cnn_head(feature_shape, use_cbam=use_cbam)

            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=3,
                    restore_best_weights=True,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=2,
                    min_lr=1e-5,
                ),
            ]

            history = model.fit(
                feature_maps[train_idx].astype(np.float32),
                labels[train_idx],
                validation_data=(
                    feature_maps[val_idx].astype(np.float32),
                    labels[val_idx],
                ),
                epochs=epochs,
                batch_size=32,
                callbacks=callbacks,
                verbose=2,
            )

            # The test split is used only once, after training and early stopping.
            probabilities = model.predict(
                feature_maps[test_idx].astype(np.float32),
                batch_size=32,
                verbose=0,
            )
            pred = np.argmax(probabilities, axis=1)

            tag = f"{model_name.replace('+', '_')}_seed{seed}"
            result = calculate_metrics(
                labels[test_idx], pred, model_name, "RGB_image", seed
            )
            save_run_outputs(
                result, labels[test_idx], pred, tag,
                history=history, model=model
            )
            records.append(result)

            print(
                f"[CNN RESULT] {model_name}, seed={seed}: "
                f"Accuracy={result['accuracy']:.4f}, "
                f"Macro-F1={result['macro_f1']:.4f}, "
                f"Balanced-Acc={result['balanced_accuracy']:.4f}"
            )
            del model
            tf.keras.backend.clear_session()

    return records


# ----------------------- Summary tables and plots -----------------------

def summarize_results(records):
    flat_rows = []
    recall_rows = []

    for item in records:
        flat_rows.append({
            "model": item["model"],
            "condition": item["condition"],
            "seed": item["seed"],
            "n_test": item["n_test"],
            "accuracy": item["accuracy"],
            "macro_f1": item["macro_f1"],
            "balanced_accuracy": item["balanced_accuracy"],
        })
        for cls, value in item["per_class_recall"].items():
            recall_rows.append({
                "model": item["model"],
                "condition": item["condition"],
                "seed": item["seed"],
                "class": cls,
                "recall": value,
            })

    run_df = pd.DataFrame(flat_rows)
    recall_df = pd.DataFrame(recall_rows)

    run_df.to_csv(
        OUT_DIR / "seed_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    recall_df.to_csv(
        OUT_DIR / "per_class_recall_each_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metric_cols = ["accuracy", "macro_f1", "balanced_accuracy"]
    summary = (
        run_df.groupby(["model", "condition"])[metric_cols]
        .agg(["mean", "std", "count"])
    )
    summary.columns = [
        f"{metric}_{stat}" for metric, stat in summary.columns
    ]
    summary = summary.reset_index()
    summary.to_csv(
        OUT_DIR / "summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    recall_summary = (
        recall_df.groupby(["model", "condition", "class"])["recall"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    recall_summary.to_csv(
        OUT_DIR / "per_class_recall_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    for metric in metric_cols:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        x_labels = []
        means = []
        stds = []
        for _, row in summary.iterrows():
            x_labels.append(f"{row['model']}\n{row['condition']}")
            means.append(row[f"{metric}_mean"])
            std_value = row[f"{metric}_std"]
            stds.append(0.0 if pd.isna(std_value) else std_value)

        x = np.arange(len(x_labels))
        ax.bar(
            x, means, yerr=stds, capsize=4,
            color="#176B63", edgecolor="white", linewidth=0.8
        )
        ax.set_xticks(x, x_labels, rotation=25, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"{metric.replace('_', ' ').title()} (mean ± std)")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"{metric}_mean_std.png", dpi=180)
        plt.close(fig)

    print("\n[SUMMARY] Mean and standard deviation:")
    print(summary.to_string(index=False))
    print(f"\n[OUTPUT] {OUT_DIR}")
    print("[OUTPUT] seed_results.csv")
    print("[OUTPUT] summary_mean_std.csv")
    print("[OUTPUT] per_class_recall_mean_std.csv")
    print("[OUTPUT] figures/*.png")


# ----------------------- Main -----------------------

def main():
    parser = argparse.ArgumentParser(
        description="Three-seed experiments for the mask classification project."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test only: 600 images, seed 42, 3 MLP epochs and 2 CNN epochs. Not final results.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=MAX_IMAGES,
        help=f"Maximum stratified sample size (default: {MAX_IMAGES}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=CNN_EPOCHS,
        help=f"Maximum CNN head epochs (default: {CNN_EPOCHS}).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
        help="Random seeds, default: 42 123 2025.",
    )
    args = parser.parse_args()

    if args.quick:
        max_images = 600
        seeds = [42]
        epochs = 2
        global MLP_EPOCHS
        MLP_EPOCHS = 3
        print("[QUICK] This is only a pipeline check, not a reportable experiment.")
    else:
        max_images = args.max_images
        seeds = args.seeds
        epochs = args.epochs

    configure_cpu()
    print("=" * 72)
    print("MASK CLASSIFICATION: THREE-SEED EXPERIMENT")
    print("=" * 72)
    print(f"Project root : {ROOT}")
    print(f"Dataset dir  : {resolve_data_dir()}")
    print(f"Sample limit : {max_images}")
    print(f"Seeds        : {seeds}")
    print(f"CNN epochs   : {epochs}")
    print(f"Output       : {OUT_DIR}")

    paths, labels = discover_and_sample(max_images)
    config = {
        "sample_seed": SAMPLE_SEED,
        "random_seeds": [int(x) for x in seeds],
        "sampled_images": int(len(paths)),
        "train_fraction": 0.70,
        "validation_fraction": 0.15,
        "test_fraction": 0.15,
        "image_size": IMAGE_SIZE,
        "cnn_epochs_max": int(epochs),
        "cnn_batch_size": CNN_BATCH_SIZE,
        "mlp_epochs_max": MLP_EPOCHS,
        "classes": CLASSES,
        "cnn_backbone": "ImageNet MobileNetV2, frozen",
        "note": "CNN feature maps cached once; trainable MLP/CBAM heads reinitialized for each seed."
    }
    (OUT_DIR / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    train_count = int(round(len(labels) * 0.70))
    print(
        f"[SPLIT] Approx. train={train_count}, "
        f"validation={int(round(len(labels)*0.15))}, "
        f"test={len(labels)-train_count-int(round(len(labels)*0.15))}"
    )

    # Extract handcrafted features once and reuse them across all seeds.
    hog_features, lbp_features = get_handcrafted_features(paths)

    all_records = []
    all_records.extend(
        run_svm_experiments(paths, labels, hog_features, lbp_features, seeds)
    )
    all_records.extend(
        run_mlp_experiments(paths, labels, hog_features, lbp_features, seeds)
    )

    # The frozen pretrained backbone is evaluated once; its cached feature maps
    # are reused for every seed and for both CNN heads.
    cnn_feature_maps = get_cnn_feature_maps(paths)
    all_records.extend(
        run_cnn_experiments(paths, labels, cnn_feature_maps, seeds, epochs)
    )

    summarize_results(all_records)

    print("\n[FINISHED]")
    print("SVM runs: 3 feature conditions x number of seeds")
    print("MLP runs: 1 condition x number of seeds")
    print("MobileNetV2 runs: 1 condition x number of seeds")
    print("MobileNetV2+CBAM runs: 1 condition x number of seeds")
    print("For the default three seeds, this produces 18 trained runs.")
    print("Use the generated CSV files for the report; do not use quick-test results.")


if __name__ == "__main__":
    main()
