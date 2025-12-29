#!/usr/bin/env python3
"""
Training Script for Multimodal Sleep Stage Classification
"""

import mne
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from model import build_model
import pickle
import re
import gc
from math import ceil
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)

# 新增：绘图（WSL/无GUI环境用 Agg）
import matplotlib
import csv
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import time

def read_training_history_csv(path: Path) -> dict[str, list[float]]:
    if not path.exists():
        raise FileNotFoundError(f"training_history.csv not found: {path}")

    cols: dict[str, list[float]] = {}
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Invalid CSV (no header): {path}")

        for name in reader.fieldnames:
            cols[name] = []

        for row in reader:
            for k, v in row.items():
                if v is None or v == "":
                    continue
                try:
                    cols[k].append(float(v))
                except ValueError:
                    # keep non-numeric columns as empty / ignored
                    pass

    return cols


def plot_training_curves(cols: dict[str, list[float]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Epoch axis
    if "epoch" in cols and len(cols["epoch"]) > 0:
        x = np.asarray(cols["epoch"], dtype=np.float64) + 1.0
    else:
        n = len(cols.get("loss", cols.get("accuracy", cols.get("acc", []))))
        x = np.arange(1, n + 1, dtype=np.float64)

    # Loss
    if "loss" in cols and len(cols["loss"]) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(x, cols["loss"], label="train_loss")
        if "val_loss" in cols and len(cols["val_loss"]) == len(cols["loss"]):
            plt.plot(x, cols["val_loss"], label="val_loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training / Validation Loss")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "curve_loss.png", dpi=150)
        plt.close()

    # Accuracy (兼容 accuracy/acc)
    acc_key = "accuracy" if ("accuracy" in cols and len(cols["accuracy"]) > 0) else ("acc" if ("acc" in cols and len(cols["acc"]) > 0) else None)
    if acc_key is not None:
        val_acc_key = "val_accuracy" if "val_accuracy" in cols else ("val_acc" if "val_acc" in cols else None)

        plt.figure(figsize=(8, 5))
        plt.plot(x, cols[acc_key], label="train_accuracy")
        if val_acc_key and len(cols.get(val_acc_key, [])) == len(cols[acc_key]):
            plt.plot(x, cols[val_acc_key], label="val_accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Training / Validation Accuracy")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "curve_accuracy.png", dpi=150)
        plt.close()

    # LR
    if "lr" in cols and len(cols["lr"]) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(x, cols["lr"], label="lr")
        plt.xlabel("Epoch")
        plt.ylabel("Learning rate")
        plt.title("Learning Rate")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "curve_lr.png", dpi=150)
        plt.close()


def read_confusion_matrix_csv(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"confusion_matrix.csv not found: {path}")
    cm = np.loadtxt(path, delimiter=",")
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Confusion matrix must be square, got shape={cm.shape} from {path}")
    return cm.astype(np.int64)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path, normalize: bool) -> None:
    cm_f = cm.astype(np.float64)
    if normalize:
        row_sum = cm_f.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        cm_plot = cm_f / row_sum
    else:
        cm_plot = cm_f

    plt.figure(figsize=(7, 6))
    im = plt.imshow(cm_plot, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix" + (" (Normalized)" if normalize else ""))
    plt.colorbar(im, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            if normalize:
                s = f"{cm_plot[i, j]:.2f}"
            else:
                s = f"{int(cm[i, j])}"
            plt.text(j, i, s, ha="center", va="center", fontsize=9)

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()

print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
np.random.seed(42)
tf.random.set_seed(42)

print("=" * 80)
print("Multimodal Sleep Stage Classification - Training")
print("=" * 80)

# Configuration
EPOCH_LENGTH_SEC = 30
SAMPLING_FREQ = 100
EPOCH_LENGTH_SAMPLES = EPOCH_LENGTH_SEC * SAMPLING_FREQ
NUM_CLASSES = 5

# 关键开关：开启磁盘缓存 + 流式训练，避免 OOM
USE_CACHE_STREAMING = True

STAGE_MAPPING = {
    'Sleep stage W': 0,
    'Sleep stage 1': 1,
    'Sleep stage 2': 2,
    'Sleep stage 3': 3,
    'Sleep stage 4': 3,
    'Sleep stage R': 4,
}
STAGE_NAMES = ['Wake', 'N1', 'N2', 'N3', 'REM']

data_dir = Path('/home/pythoner/LearnSleep/data')
model_dir = Path('/home/pythoner/LearnSleep/models')
results_dir = Path('/home/pythoner/LearnSleep/results')

psg_dir = data_dir / 'PSG'
hypnogram_dir = data_dir / 'Hypnogram'

print("\n1. Loading and preprocessing data...")

# 预先根据数字编号索引 Hypnogram 文件
hypnogram_map = {}
for hyp_file in sorted(hypnogram_dir.glob('*-Hypnogram.edf')):
    hyp_match = re.search(r'(\d{4})', hyp_file.stem)
    if not hyp_match:
        print(f"Warning: Cannot extract 4-digit id from {hyp_file.name}")
        continue
    hyp_num = hyp_match.group(1)
    hypnogram_map.setdefault(hyp_num, []).append(hyp_file)

# 收集 PSG/Hypnogram 配对
file_pairs = []
for psg_file in sorted(psg_dir.glob('*-PSG.edf')):
    match = re.search(r'(\d{4})', psg_file.stem)
    if not match:
        print(f"Warning: Cannot extract 4-digit id from {psg_file.name}")
        continue
    num = match.group(1)
    candidates = hypnogram_map.get(num, [])
    if not candidates:
        print(f"Warning: Hypnogram file not found for {psg_file.name}")
        continue
    if len(candidates) > 1:
        print(f"Warning: Multiple hypnogram files found for {psg_file.name}, using {candidates[0].name}")
    file_pairs.append((psg_file, candidates[0]))

if not USE_CACHE_STREAMING:
    # ...existing code...
    raise RuntimeError("USE_CACHE_STREAMING=False 路径未在此补丁中维护，请使用流式训练路径。")

# ---------------------------------------------------------------------
# A) 每个 PSG 生成 epoch 样本后立刻落盘（results/cache_npz/*.npz）
# ---------------------------------------------------------------------
cache_dir = results_dir / "cache_npz"
cache_dir.mkdir(parents=True, exist_ok=True)

# 缓存写盘策略：压缩更省空间但更慢；不压缩更快
CACHE_COMPRESS = False

print("\n2. Caching epochs to disk (per PSG file)...")
total_duration = 0.0
total_epoch_count = 0
label_list_for_weights = []

cached_npz_files = []

needed_chs = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal", "EMG submental"]

for psg_file, hypno_file in file_pairs:
    t0 = time.perf_counter()

    out_npz = cache_dir / f"{psg_file.stem}.npz"
    if out_npz.exists():
        # 直接复用缓存，避免重复准备数据
        cached_npz_files.append(out_npz)
        with np.load(out_npz) as d:
            labels = d["labels"].astype(np.int32)
        total_epoch_count += int(labels.shape[0])
        label_list_for_weights.append(labels)

        dt = time.perf_counter() - t0
        print(f"   {psg_file.name}: cache hit, epochs={labels.shape[0]}, {dt:.2f}s")
        continue

    raw = mne.io.read_raw_edf(
        psg_file,
        preload=True,
        verbose=False,
        include=needed_chs,   # 只读需要的通道，显著减少 IO/解码成本
    )
    annot = mne.read_annotations(hypno_file)

    eeg_fpz_cz = raw.get_data(picks="EEG Fpz-Cz")[0]
    eeg_pz_oz = raw.get_data(picks="EEG Pz-Oz")[0]
    eog = raw.get_data(picks="EOG horizontal")[0]
    emg = raw.get_data(picks="EMG submental")[0]

    duration_hr = len(eeg_fpz_cz) / SAMPLING_FREQ / 3600
    total_duration += duration_hr

    eeg_epochs = []
    eog_epochs = []
    emg_epochs = []
    labels = []

    for onset, duration, description in zip(annot.onset, annot.duration, annot.description):
        if description in STAGE_MAPPING:
            start_sample = int(onset * SAMPLING_FREQ)
            end_sample = start_sample + EPOCH_LENGTH_SAMPLES
            if end_sample <= len(eeg_fpz_cz):
                eeg_epoch = np.stack(
                    [eeg_fpz_cz[start_sample:end_sample], eeg_pz_oz[start_sample:end_sample]],
                    axis=-1
                )
                eog_epoch = eog[start_sample:end_sample].reshape(-1, 1)
                emg_epoch = emg[start_sample:end_sample].reshape(-1, 1)
                eeg_epochs.append(eeg_epoch)
                eog_epochs.append(eog_epoch)
                emg_epochs.append(emg_epoch)
                labels.append(STAGE_MAPPING[description])

    eeg_epochs = np.asarray(eeg_epochs, dtype=np.float32)
    eog_epochs = np.asarray(eog_epochs, dtype=np.float32)
    emg_epochs = np.asarray(emg_epochs, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)

    if len(labels) == 0:
        # 清理并跳过空文件
        del raw
        gc.collect()
        continue

    if CACHE_COMPRESS:
        np.savez_compressed(out_npz, eeg=eeg_epochs, eog=eog_epochs, emg=emg_epochs, labels=labels)
    else:
        np.savez(out_npz, eeg=eeg_epochs, eog=eog_epochs, emg=emg_epochs, labels=labels)

    cached_npz_files.append(out_npz)
    total_epoch_count += len(labels)
    label_list_for_weights.append(labels)

    # 释放大对象，避免累积
    del raw, eeg_epochs, eog_epochs, emg_epochs, labels
    gc.collect()

    dt = time.perf_counter() - t0
    print(f"   {psg_file.name}: cached -> {out_npz.name}, {dt:.2f}s")

label_all = np.concatenate(label_list_for_weights, axis=0) if label_list_for_weights else np.array([], dtype=np.int32)

print(f"\n   Total recording duration: {total_duration:.2f} hours")
print(f"   Total cached files: {len(cached_npz_files)}")
print(f"   Total 30s segments (sleep-epochs): {total_epoch_count}")

print("\n3. Class distribution (global, from cached labels):")
for i, stage_name in enumerate(STAGE_NAMES):
    count = int(np.sum(label_all == i))
    percentage = (count / len(label_all) * 100) if len(label_all) else 0.0
    print(f"   {stage_name:8s}: {count:6d} segments ({percentage:5.1f}%)")

# ---------------------------------------------------------------------
# B) 文件级划分 train/val/test（避免同一夜泄漏）
# ---------------------------------------------------------------------
print("\n4. Splitting files into train/validation/test sets (file-level)...")
train_files, test_files = train_test_split(
    cached_npz_files, test_size=0.2, random_state=42
)
train_files, val_files = train_test_split(
    train_files, test_size=0.25, random_state=42
)

def _count_segments(npz_paths):
    total = 0
    for p in npz_paths:
        with np.load(p) as d:
            total += int(d["labels"].shape[0])
    return total

n_train = _count_segments(train_files)
n_val = _count_segments(val_files)
n_test = _count_segments(test_files)

print(f"   Training segments:   {n_train}")
print(f"   Validation segments: {n_val}")
print(f"   Test segments:       {n_test}")

# ---------------------------------------------------------------------
# C) 只用训练集拟合 scaler（partial_fit，避免泄漏 + 不吃内存）
# ---------------------------------------------------------------------
print("\n5. Fitting scalers on TRAIN files only (partial_fit)...")
eeg_scaler = StandardScaler()
eog_scaler = StandardScaler()
emg_scaler = StandardScaler()

for p in train_files:
    with np.load(p) as d:
        eeg = d["eeg"].reshape(-1, 2)
        eog = d["eog"].reshape(-1, 1)
        emg = d["emg"].reshape(-1, 1)
        eeg_scaler.partial_fit(eeg)
        eog_scaler.partial_fit(eog)
        emg_scaler.partial_fit(emg)

with open(model_dir / 'scalers.pkl', 'wb') as f:
    pickle.dump({'eeg_scaler': eeg_scaler, 'eog_scaler': eog_scaler, 'emg_scaler': emg_scaler}, f)
print("   Scalers saved.")

# ---------------------------------------------------------------------
# D) class_weight（按训练集标签计算更合理）
# ---------------------------------------------------------------------
print("\n6. Computing class weights (TRAIN only)...")
train_labels_for_weight = []
for p in train_files:
    with np.load(p) as d:
        train_labels_for_weight.append(d["labels"])
train_labels_for_weight = np.concatenate(train_labels_for_weight, axis=0)

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_labels_for_weight),
    y=train_labels_for_weight
)
class_weight_dict = {i: float(w) for i, w in enumerate(class_weights)}

for i, stage_name in enumerate(STAGE_NAMES):
    if i in class_weight_dict:
        print(f"   {stage_name:8s}: {class_weight_dict[i]:.3f}")

# ---------------------------------------------------------------------
# E) tf.data：从磁盘逐个 npz 读取 -> 在线 transform -> batch
# ---------------------------------------------------------------------
print("\n7. Building tf.data datasets...")

def make_dataset(npz_paths, batch_size=32, shuffle=False, repeat=True):
    npz_paths = list(npz_paths)

    def gen():
        paths = list(npz_paths)

        while True:
            if shuffle:
                np.random.shuffle(paths)

            for p in paths:
                with np.load(p) as d:
                    eeg = d["eeg"].astype(np.float32)
                    eog = d["eog"].astype(np.float32)
                    emg = d["emg"].astype(np.float32)
                    labels = d["labels"].astype(np.int32)

                # 在线标准化
                eeg = eeg_scaler.transform(eeg.reshape(-1, 2)).reshape(eeg.shape).astype(np.float32)
                eog = eog_scaler.transform(eog.reshape(-1, 1)).reshape(eog.shape).astype(np.float32)
                emg = emg_scaler.transform(emg.reshape(-1, 1)).reshape(emg.shape).astype(np.float32)

                idx = np.arange(labels.shape[0])
                if shuffle:
                    np.random.shuffle(idx)

                for i in idx:
                    y = keras.utils.to_categorical(labels[i], num_classes=NUM_CLASSES).astype(np.float32)
                    yield (eeg[i], eog[i], emg[i]), y

            if not repeat:
                break

    output_signature = (
        (
            tf.TensorSpec(shape=(EPOCH_LENGTH_SAMPLES, 2), dtype=tf.float32),
            tf.TensorSpec(shape=(EPOCH_LENGTH_SAMPLES, 1), dtype=tf.float32),
            tf.TensorSpec(shape=(EPOCH_LENGTH_SAMPLES, 1), dtype=tf.float32),
        ),
        tf.TensorSpec(shape=(NUM_CLASSES,), dtype=tf.float32),
    )

    ds = tf.data.Dataset.from_generator(gen, output_signature=output_signature)
    # 关键：不要 ds.shuffle(10000)，否则会缓存 10000 个“大样本”导致 OOM
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(1)  # 关键：限制预取，降低峰值内存
    return ds

BATCH_SIZE = 16
train_ds = make_dataset(train_files, batch_size=BATCH_SIZE, shuffle=True, repeat=True)
val_ds = make_dataset(val_files, batch_size=BATCH_SIZE, shuffle=False, repeat=True)
test_ds_eval = make_dataset(test_files, batch_size=BATCH_SIZE, shuffle=False, repeat=False)

train_steps = ceil(n_train / BATCH_SIZE)
val_steps = ceil(n_val / BATCH_SIZE)
test_steps = ceil(n_test / BATCH_SIZE)

# Build model
print("\n8. Building model...")
model = build_model(num_classes=NUM_CLASSES, epoch_length=EPOCH_LENGTH_SAMPLES)
print("\nModel Summary:")
model.summary()

class LogLearningRate(keras.callbacks.Callback):
    """把当前学习率写入 logs，便于 CSVLogger 记录并画 lr 曲线。"""
    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            logs = {}
        opt = self.model.optimizer
        try:
            lr_obj = opt.learning_rate
            # schedule
            if isinstance(lr_obj, tf.keras.optimizers.schedules.LearningRateSchedule):
                lr_val = float(lr_obj(opt.iterations).numpy())
            else:
                lr_val = float(tf.keras.backend.get_value(lr_obj))
            logs["lr"] = lr_val
        except Exception:
            # 忽略学习率读取失败，不影响训练
            pass

callbacks = [
    keras.callbacks.ModelCheckpoint(
        str(model_dir / 'best_model.keras'),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    ),
    LogLearningRate(),
    keras.callbacks.CSVLogger(str(results_dir / 'training_history.csv'))
]

print("\n9. Training model (streaming)...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=100,
    steps_per_epoch=train_steps,
    validation_steps=val_steps,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1
)

# 训练结束后保存训练曲线（从 CSV 读，而不是直接传 history 对象）
plots_dir = results_dir / "plots"
history_csv = results_dir / "training_history.csv"
cols = read_training_history_csv(history_csv)
plot_training_curves(cols, plots_dir)
print(f"   Training curves saved to: {plots_dir}")

model.save(model_dir / 'final_model.keras')
print(f"\n   Final model saved to: {model_dir / 'final_model.keras'}")

print("\n10. Evaluating on test set...")

# 先跑一次 evaluate 拿到 loss（可选，但写 summary 用得上）
eval_out = model.evaluate(test_ds_eval, verbose=0)
test_loss = float(eval_out[0])

# 重新构建一个不 repeat 的 dataset 用于导出 y_true/y_pred（避免 evaluate 消耗迭代器）
test_ds_eval = make_dataset(test_files, batch_size=BATCH_SIZE, shuffle=False, repeat=False)

y_true = []
for _, y_batch in test_ds_eval:
    y_true.append(np.argmax(y_batch.numpy(), axis=1))
y_true = np.concatenate(y_true, axis=0)

test_ds_eval = make_dataset(test_files, batch_size=BATCH_SIZE, shuffle=False, repeat=False)
y_prob = model.predict(test_ds_eval, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

acc = float(np.mean(y_pred == y_true))
macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
bal_acc = float(balanced_accuracy_score(y_true, y_pred))
kappa = float(cohen_kappa_score(y_true, y_pred))

print(f"   Test Loss:              {test_loss:.4f}")
print(f"   Test Accuracy:          {acc:.4f}")
print(f"   Test Macro-F1:          {macro_f1:.4f}")
print(f"   Test Weighted-F1:       {weighted_f1:.4f}")
print(f"   Test Balanced Accuracy: {bal_acc:.4f}")
print(f"   Test Cohen's Kappa:     {kappa:.4f}")

# 混淆矩阵
cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
cm_path = results_dir / "confusion_matrix.csv"
np.savetxt(cm_path, cm, delimiter=",", fmt="%d")
print(f"   Confusion matrix saved to: {cm_path}")

# 新增：保存混淆矩阵图片（原始 + 归一化）
plot_confusion_matrix(cm, STAGE_NAMES, plots_dir / "confusion_matrix.png", normalize=False)
plot_confusion_matrix(cm, STAGE_NAMES, plots_dir / "confusion_matrix_norm.png", normalize=True)
print(f"   Confusion matrix plots saved to: {plots_dir}")

# 分类报告（每类 Precision/Recall/F1/Support）
report = classification_report(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=STAGE_NAMES,
    digits=4
)

report_path = results_dir / "classification_report.txt"
with open(report_path, "w") as f:
    f.write(report + "\n")
    f.write("\nSummary:\n")
    f.write(f"Accuracy: {acc:.4f}\n")
    f.write(f"Macro-F1: {macro_f1:.4f}\n")
    f.write(f"Weighted-F1: {weighted_f1:.4f}\n")
    f.write(f"Balanced Accuracy: {bal_acc:.4f}\n")
    f.write(f"Cohen's Kappa: {kappa:.4f}\n")

print(f"   Classification report saved to: {report_path}")

# （可选）保存预测概率，便于画 ROC/PR 或分析错误样本
proba_path = results_dir / "test_pred_proba.npy"
np.save(proba_path, y_prob)
print(f"   Test predicted probabilities saved to: {proba_path}")

# 保存测试文件列表（替代巨大 test_data.npz）
with open(results_dir / "test_files.txt", "w") as f:
    for p in test_files:
        f.write(str(p) + "\n")
print(f"\n   Test file list saved to: {results_dir / 'test_files.txt'}")

with open(results_dir / 'training_summary.txt', 'w') as f:
    f.write("Multimodal Sleep Stage Classification - Training Summary\n")
    f.write("=" * 80 + "\n\n")
    f.write("Dataset: Sleep-EDF\n")
    f.write(f"Total segments (30s): {total_epoch_count}\n")
    f.write(f"Training segments: {n_train}\n")
    f.write(f"Validation segments: {n_val}\n")
    f.write(f"Test segments: {n_test}\n\n")
    f.write(f"Model parameters: {model.count_params():,}\n\n")
    f.write("Test Results:\n")
    f.write(f"  Loss: {test_loss:.4f}\n")
    f.write(f"  Accuracy: {acc:.4f}\n")
    f.write(f"  Macro-F1: {macro_f1:.4f}\n")
    f.write(f"  Weighted-F1: {weighted_f1:.4f}\n")
    f.write(f"  Balanced Accuracy: {bal_acc:.4f}\n")
    f.write(f"  Cohen's Kappa: {kappa:.4f}\n")

print("\n" + "=" * 80)
print("Training complete!")
print("=" * 80)

