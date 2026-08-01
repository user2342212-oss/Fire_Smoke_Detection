#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch

torch.__version__


# In[1]:


# Core libraries
import os
import sys
import glob
import random
import time
from pathlib import Path

# Deep learning / CV
import torch
import cv2
from ultralytics import YOLO

# Data handling & visualization
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt

print("All libraries imported successfully.")


# In[2]:


print(f"Python version      : {sys.version}")
print(f"PyTorch version      : {torch.__version__}")
print(f"CUDA available       : {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU Name             : {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version         : {torch.version.cuda}")
else:
    print("No GPU detected — training will run on CPU (slower).")

print(f"OpenCV version       : {cv2.__version__}")

import ultralytics
print(f"Ultralytics version  : {ultralytics.__version__}")


# In[3]:


# Define base dataset path (Windows path, as provided)
DATASET_PATH = Path(r"D:\Smoke_Fire_D")

# Define project working directory (where outputs/results will be saved)
PROJECT_DIR = Path.cwd() / "Fire_Smoke_Detection_Project"
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "models"

try:
    for folder in [PROJECT_DIR, RESULTS_DIR, MODELS_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
    print(f"Project directory ready at: {PROJECT_DIR}")
    print(f"Dataset path set to       : {DATASET_PATH}")
except Exception as e:
    print(f"Error creating project directories: {e}")


# # Dataset Verification

# In[4]:


# Expected structure inside DATASET_PATH
required_paths = {
    "train_images": DATASET_PATH / "data" / "train" / "images",
    "train_labels": DATASET_PATH / "data" / "train" / "labels",
    "val_images":   DATASET_PATH / "data" / "val" / "images",
    "val_labels":   DATASET_PATH / "data" / "val" / "labels",
    "test_images":  DATASET_PATH / "data" / "test" / "images",
    "test_labels":  DATASET_PATH / "data" / "test" / "labels",
}

print("Verifying dataset folder structure...\n")
all_ok = True
for name, path in required_paths.items():
    exists = path.exists()
    status = "OK" if exists else "MISSING"
    print(f"{name:15s} -> {path}  [{status}]")
    if not exists:
        all_ok = False

if all_ok:
    print("\nAll required dataset folders found.")
else:
    print("\nWarning: some folders are missing. Please check the dataset path.")


# In[5]:


data_yaml_path = DATASET_PATH / "data.yaml"

try:
    with open(data_yaml_path, "r") as f:
        data_config = yaml.safe_load(f)

    print("data.yaml contents:\n")
    for key, value in data_config.items():
        print(f"{key}: {value}")
except FileNotFoundError:
    print(f"Error: data.yaml not found at {data_yaml_path}")
except yaml.YAMLError as e:
    print(f"Error parsing data.yaml: {e}")


# In[6]:


try:
    class_names = data_config.get("names", [])
    num_classes = data_config.get("nc", len(class_names))

    print(f"Number of classes: {num_classes}")
    print("Class names:")
    for idx, name in enumerate(class_names):
        print(f"  {idx}: {name}")
except NameError:
    print("Error: data_config not loaded. Run the previous cell first.")


# In[7]:


def count_files(folder: Path, extensions):
    """Count files in a folder matching given extensions."""
    if not folder.exists():
        return 0
    return sum(1 for f in folder.iterdir() if f.suffix.lower() in extensions)

image_exts = {".jpg", ".jpeg", ".png"}
label_exts = {".txt"}

splits = ["train", "val", "test"]
counts = []

for split in splits:
    img_count = count_files(DATASET_PATH / "data" / split / "images", image_exts)
    lbl_count = count_files(DATASET_PATH / "data" / split / "labels", label_exts)
    counts.append({"split": split, "images": img_count, "labels": lbl_count})

counts_df = pd.DataFrame(counts)
print(counts_df.to_string(index=False))


# In[8]:


def verify_split_correspondence(split_name):
    img_dir = DATASET_PATH / "data" / split_name / "images"
    lbl_dir = DATASET_PATH / "data" / split_name / "labels"

    if not img_dir.exists() or not lbl_dir.exists():
        print(f"{split_name}: folder missing, skipping check.")
        return

    image_stems = {f.stem for f in img_dir.iterdir() if f.suffix.lower() in image_exts}
    label_stems = {f.stem for f in lbl_dir.iterdir() if f.suffix.lower() in label_exts}

    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems

    print(f"\n{split_name.upper()} split:")
    print(f"  Images without matching labels: {len(missing_labels)}")
    print(f"  Labels without matching images: {len(missing_images)}")

    if missing_labels:
        print(f"  Example missing labels for: {list(missing_labels)[:5]}")
    if missing_images:
        print(f"  Example missing images for: {list(missing_images)[:5]}")

for split in splits:
    verify_split_correspondence(split)


# # Exploratory Data Analysis

# In[9]:


def get_image_sizes(img_dir: Path, sample_size=None):
    """Return list of (width, height) for images in a folder."""
    files = [f for f in img_dir.iterdir() if f.suffix.lower() in image_exts]
    if sample_size:
        files = random.sample(files, min(sample_size, len(files)))

    sizes = []
    for f in files:
        img = cv2.imread(str(f))
        if img is not None:
            h, w = img.shape[:2]
            sizes.append((w, h))
    return sizes

train_img_dir = DATASET_PATH / "data" / "train" / "images"
sizes = get_image_sizes(train_img_dir, sample_size=300)

widths, heights = zip(*sizes) if sizes else ([], [])
print(f"Sampled {len(sizes)} images")
print(f"Width  -> min: {min(widths)}, max: {max(widths)}, mean: {np.mean(widths):.1f}")
print(f"Height -> min: {min(heights)}, max: {max(heights)}, mean: {np.mean(heights):.1f}")

plt.figure(figsize=(8, 6), dpi=150)
plt.scatter(widths, heights, alpha=0.5, color="steelblue")
plt.title("Image Size Distribution (Train Set Sample)", fontsize=13, fontweight="bold")
plt.xlabel("Width (px)")
plt.ylabel("Height (px)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "image_size_distribution.png")
plt.show()


# In[10]:


def parse_yolo_labels(label_dir: Path):
    """Parse all YOLO label files into a DataFrame of class_id, x, y, w, h."""
    records = []
    for lbl_file in label_dir.glob("*.txt"):
        try:
            with open(lbl_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls_id, x, y, w, h = map(float, parts)
                        records.append({"class_id": int(cls_id), "x": x, "y": y, "w": w, "h": h})
        except Exception as e:
            print(f"Error reading {lbl_file}: {e}")
    return pd.DataFrame(records)

train_label_dir = DATASET_PATH / "data" / "train" / "labels"
bbox_df = parse_yolo_labels(train_label_dir)

print(f"Total bounding boxes (train): {len(bbox_df)}")
print("\nBounding box width/height statistics (normalized):")
print(bbox_df[["w", "h"]].describe())

# Class distribution plot
class_counts = bbox_df["class_id"].map(lambda i: class_names[i] if i < len(class_names) else str(i)).value_counts()

plt.figure(figsize=(8, 6), dpi=150)
class_counts.plot(kind="bar", color=["firebrick", "gray"][:len(class_counts)])
plt.title("Class Distribution (Train Set)", fontsize=13, fontweight="bold")
plt.xlabel("Class")
plt.ylabel("Number of Annotations")
plt.grid(True, axis="y", linestyle="--", alpha=0.6)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "class_distribution.png")
plt.show()


# In[10]:


def detect_corrupted_images(img_dir: Path):
    corrupted = []
    for f in img_dir.iterdir():
        if f.suffix.lower() in image_exts:
            img = cv2.imread(str(f))
            if img is None:
                corrupted.append(f.name)
    return corrupted

corrupted_train = detect_corrupted_images(train_img_dir)
print(f"Corrupted images detected in train set: {len(corrupted_train)}")
if corrupted_train:
    print(f"Examples: {corrupted_train[:5]}")

# Reuse missing-label/missing-image check from Section 2 for train split
verify_split_correspondence("train")


# In[11]:


def visualize_random_samples(img_dir: Path, lbl_dir: Path, n=4):
    img_files = [f for f in img_dir.iterdir() if f.suffix.lower() in image_exts]
    sample_files = random.sample(img_files, min(n, len(img_files)))

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), dpi=150)
    if n == 1:
        axes = [axes]

    for ax, img_path in zip(axes, sample_files):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        label_path = lbl_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls_id, xc, yc, bw, bh = map(float, parts)
                        x1 = int((xc - bw / 2) * w)
                        y1 = int((yc - bh / 2) * h)
                        x2 = int((xc + bw / 2) * w)
                        y2 = int((yc + bh / 2) * h)
                        label = class_names[int(cls_id)] if int(cls_id) < len(class_names) else str(int(cls_id))
                        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                        cv2.putText(img, label, (x1, max(y1 - 5, 0)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        ax.imshow(img)
        ax.set_title(img_path.name, fontsize=9)
        ax.axis("off")

    plt.suptitle("Random Training Samples with Ground-Truth Boxes", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "random_samples_visualization.png")
    plt.show()

visualize_random_samples(train_img_dir, train_label_dir, n=4)


# # Image Preprocessing

# In[12]:


def verify_annotation_bounds(label_dir: Path):
    """Check that all YOLO annotation values are normalized within [0, 1]."""
    invalid_entries = []
    for lbl_file in label_dir.glob("*.txt"):
        with open(lbl_file, "r") as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split()
                if len(parts) != 5:
                    invalid_entries.append((lbl_file.name, line_num, "wrong field count"))
                    continue
                cls_id, x, y, w, h = parts
                values = [float(x), float(y), float(w), float(h)]
                if any(v < 0 or v > 1 for v in values):
                    invalid_entries.append((lbl_file.name, line_num, "out of [0,1] range"))
    return invalid_entries

train_label_dir = DATASET_PATH / "data" / "train" / "labels"
invalid = verify_annotation_bounds(train_label_dir)

print(f"Invalid annotation entries found: {len(invalid)}")
if invalid:
    for entry in invalid[:10]:
        print(f"  File: {entry[0]}, Line: {entry[1]}, Issue: {entry[2]}")
else:
    print("All annotations are correctly normalized within [0, 1].")


# In[13]:


def demonstrate_resize_normalize(img_path: Path, target_size=640):
    img = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize (letterbox-style, preserving aspect ratio)
    h, w = img_rgb.shape[:2]
    scale = target_size / max(h, w)
    resized = cv2.resize(img_rgb, (int(w * scale), int(h * scale)))

    # Normalize to [0, 1]
    normalized = resized.astype(np.float32) / 255.0

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), dpi=150)
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"Original ({w}x{h})", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(normalized)
    axes[1].set_title(f"Resized to {target_size} & Normalized", fontsize=11)
    axes[1].axis("off")

    plt.suptitle("Preprocessing Demonstration", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "preprocessing_demo.png")
    plt.show()

    return normalized

sample_img = next(train_img_dir.glob("*.jpg"))
_ = demonstrate_resize_normalize(sample_img)


# In[14]:


from ultralytics.data.augment import Compose, RandomHSV, RandomFlip

def preview_augmentations(img_path: Path, label_path: Path, n_variants=4):
    img = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, n_variants + 1, figsize=(5 * (n_variants + 1), 5), dpi=150)
    axes[0].imshow(img_rgb)
    axes[0].set_title("Original", fontsize=10)
    axes[0].axis("off")

    for i in range(1, n_variants + 1):
        augmented = img_rgb.copy()
        # Simple HSV jitter as a lightweight visual preview
        hsv = cv2.cvtColor(augmented, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] *= random.uniform(0.7, 1.3)  # saturation
        hsv[..., 2] *= random.uniform(0.7, 1.3)  # brightness
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        augmented = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

        if random.random() > 0.5:
            augmented = cv2.flip(augmented, 1)  # horizontal flip

        axes[i].imshow(augmented)
        axes[i].set_title(f"Augmented {i}", fontsize=10)
        axes[i].axis("off")

    plt.suptitle("Data Augmentation Preview (HSV jitter + flip)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "augmentation_preview.png")
    plt.show()

sample_label = train_label_dir / f"{sample_img.stem}.txt"
preview_augmentations(sample_img, sample_label, n_variants=4)


# # YOLOv8 Model (loading and training)

# In[15]:


try:
    model = YOLO("yolov8n.pt")  # downloads pretrained weights if not cached locally
    print("YOLOv8n pretrained model loaded successfully.")
    print(model.info())
except Exception as e:
    print(f"Error loading YOLOv8n model: {e}")


# In[16]:


train_params = {
    "data": str(DATASET_PATH / "data.yaml"),
    "epochs": 5,
    "imgsz": 640,
    "batch": 16,
    "patience": 2,
    "optimizer": "auto",
    "lr0": 0.01,
    "project": str(RESULTS_DIR),
    "name": "fire_smoke_yolov8n",
    "device": 0 if torch.cuda.is_available() else "cpu",
    "workers": 4,
    "seed": 42,
    "verbose": True,
    "augment": False,   # disables Albumentations pipeline to avoid the polars/AVX2 crash
}

print("Training configuration:")
for k, v in train_params.items():
    print(f"  {k}: {v}")


# In[17]:


# Rebuild data.yaml with correct paths matching the actual folder structure
fixed_data_yaml = {
    "path": str(DATASET_PATH),              # D:\Smoke_Fire_D
    "train": "data/train/images",
    "val": "data/val/images",
    "test": "data/test/images",
    "nc": data_config["nc"],
    "names": data_config["names"],
}

fixed_yaml_path = DATASET_PATH / "data_fixed.yaml"

try:
    with open(fixed_yaml_path, "w") as f:
        yaml.dump(fixed_data_yaml, f, default_flow_style=False)
    print(f"Fixed data.yaml written to: {fixed_yaml_path}")
    with open(fixed_yaml_path, "r") as f:
        print(f.read())
except Exception as e:
    print(f"Error writing fixed data.yaml: {e}")

# Point training config at the fixed file
train_params["data"] = str(fixed_yaml_path)
print(f"Using dataset config: {train_params['data']}")


# In[18]:


try:
    print("Starting YOLOv8n training...\n")
    results = model.train(**train_params)
    print("\nTraining completed successfully.")
except Exception as e:
    print(f"Error during training: {e}")


# In[19]:


try:
    val_results = model.val(data=str(fixed_yaml_path))
    print("\nValidation completed.")
    print(f"mAP@0.5:      {val_results.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {val_results.box.map:.4f}")
except Exception as e:
    print(f"Error during validation: {e}")


# In[20]:


run_dir = Path(train_params["project"]) / train_params["name"]
best_model_path = run_dir / "weights" / "best.pt"
last_model_path = run_dir / "weights" / "last.pt"

try:
    if best_model_path.exists():
        saved_best = MODELS_DIR / "best.pt"
        saved_best.write_bytes(best_model_path.read_bytes())
        print(f"Best model saved to: {saved_best}")

    if last_model_path.exists():
        saved_last = MODELS_DIR / "last.pt"
        saved_last.write_bytes(last_model_path.read_bytes())
        print(f"Last model saved to: {saved_last}")
except Exception as e:
    print(f"Error saving model weights: {e}")


# # Training Analysis (loss/precision/recall/F1/PR curves)

# In[21]:


# Auto-detect the most recently modified run folder matching the base name
project_dir = Path(train_params["project"])
matching_runs = sorted(
    [d for d in project_dir.glob(f"{train_params['name']}*") if d.is_dir()],
    key=lambda d: d.stat().st_mtime
)

if matching_runs:
    run_dir = matching_runs[-1]  # most recently modified run
    print(f"Using latest run directory: {run_dir}")
else:
    run_dir = None
    print(f"No run directories found matching '{train_params['name']}*' in {project_dir}")

results_csv = run_dir / "results.csv" if run_dir else None

try:
    if results_csv is None or not results_csv.exists():
        raise FileNotFoundError
    results_df = pd.read_csv(results_csv)
    results_df.columns = results_df.columns.str.strip()
    print(f"Training results loaded from: {results_csv}")
    print(f"Total epochs recorded: {len(results_df)}")
    print(results_df.columns.tolist())
except FileNotFoundError:
    print(f"Error: results.csv not found at {results_csv}. Ensure training completed.")


# In[22]:


try:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=150)
    loss_pairs = [
        ("train/box_loss", "val/box_loss", "Box Loss"),
        ("train/cls_loss", "val/cls_loss", "Classification Loss"),
        ("train/dfl_loss", "val/dfl_loss", "DFL Loss"),
    ]

    if results_df is None or results_df.empty:
        raise ValueError("results_df is empty or not loaded — run the results-loading cell first.")

    for ax, (train_col, val_col, title) in zip(axes, loss_pairs):
        if train_col in results_df.columns and val_col in results_df.columns:
            ax.plot(results_df["epoch"], results_df[train_col], label="Train", color="steelblue")
            ax.plot(results_df["epoch"], results_df[val_col], label="Validation", color="firebrick")
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.6)
        else:
            ax.set_visible(False)
            print(f"Warning: columns '{train_col}' / '{val_col}' not found — skipping {title}.")

    plt.suptitle("Training vs Validation Loss Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "loss_curves.png")
    plt.show()
except Exception as e:
    print(f"Error plotting loss curves: {e}")


# In[23]:


try:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=150)

    metric_cols = [
        ("metrics/precision(B)", "Precision", "seagreen"),
        ("metrics/recall(B)", "Recall", "darkorange"),
        ("metrics/mAP50(B)", "mAP@0.5", "purple"),
    ]

    for ax, (col, title, color) in zip(axes, metric_cols):
        if col in results_df.columns:
            ax.plot(results_df["epoch"], results_df[col], color=color, linewidth=2)
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(title)
            ax.grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("Precision, Recall, and mAP@0.5 Across Training", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "precision_recall_map_curves.png")
    plt.show()
except Exception as e:
    print(f"Error plotting precision/recall/mAP curves: {e}")


# In[24]:


auto_generated_plots = {
    "PR Curve": run_dir / "PR_curve.png",
    "F1 Curve": run_dir / "F1_curve.png",
    "Precision Curve": run_dir / "P_curve.png",
    "Recall Curve": run_dir / "R_curve.png",
}

for title, path in auto_generated_plots.items():
    if path.exists():
        img = plt.imread(path)
        plt.figure(figsize=(8, 6), dpi=150)
        plt.imshow(img)
        plt.title(title, fontsize=13, fontweight="bold")
        plt.axis("off")
        plt.tight_layout()
        plt.show()
    else:
        print(f"{title} not found at {path}")


# In[25]:


try:
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    ax.plot(results_df["epoch"], results_df["metrics/precision(B)"], label="Precision", color="seagreen")
    ax.plot(results_df["epoch"], results_df["metrics/recall(B)"], label="Recall", color="darkorange")
    ax.plot(results_df["epoch"], results_df["metrics/mAP50(B)"], label="mAP@0.5", color="purple")
    ax.plot(results_df["epoch"], results_df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95", color="crimson")

    ax.set_title("Combined Learning Curves", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "combined_learning_curves.png")
    plt.show()
except Exception as e:
    print(f"Error plotting combined learning curves: {e}")


# In[26]:


try:
    best_epoch = results_df["metrics/mAP50(B)"].idxmax()
    summary = {
        "Total Epochs Trained": len(results_df),
        "Best Epoch (by mAP@0.5)": int(results_df.loc[best_epoch, "epoch"]),
        "Best Precision": round(results_df.loc[best_epoch, "metrics/precision(B)"], 4),
        "Best Recall": round(results_df.loc[best_epoch, "metrics/recall(B)"], 4),
        "Best mAP@0.5": round(results_df.loc[best_epoch, "metrics/mAP50(B)"], 4),
        "Best mAP@0.5:0.95": round(results_df.loc[best_epoch, "metrics/mAP50-95(B)"], 4),
        "Final Train Box Loss": round(results_df["train/box_loss"].iloc[-1], 4),
        "Final Val Box Loss": round(results_df["val/box_loss"].iloc[-1], 4),
    }

    print("Training Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
except Exception as e:
    print(f"Error generating training summary: {e}")


# # Performance Evaluation

# In[28]:


try:
    best_model_path = MODELS_DIR / "best.pt"

    # If best.pt is missing from MODELS_DIR, auto-locate it from the latest run folder
    if not best_model_path.exists():
        print(f"{best_model_path} not found — searching latest run directory instead.")

        project_dir = Path(train_params["project"])
        matching_runs = sorted(
            [d for d in project_dir.glob(f"{train_params['name']}*") if d.is_dir()],
            key=lambda d: d.stat().st_mtime
        )

        if not matching_runs:
            raise FileNotFoundError(f"No run directories found matching '{train_params['name']}*' in {project_dir}")

        run_dir = matching_runs[-1]
        run_best_path = run_dir / "weights" / "best.pt"

        if not run_best_path.exists():
            raise FileNotFoundError(f"best.pt not found at {run_best_path} either — check if training completed.")

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        best_model_path.write_bytes(run_best_path.read_bytes())
        print(f"Recovered best.pt from {run_best_path} -> {best_model_path}")

    best_model = YOLO(str(best_model_path))
    print("Best model loaded for evaluation.")

    eval_results = best_model.val(data=train_params["data"], split="val")
    print("\nFinal validation completed.")

except Exception as e:
    print(f"Error during final evaluation: {e}")


# In[29]:


try:
    precision = eval_results.box.mp        # mean precision
    recall = eval_results.box.mr           # mean recall
    map50 = eval_results.box.map50
    map50_95 = eval_results.box.map

    f1 = 2 * (precision * recall) / (precision + recall + 1e-16)

    metrics_summary = {
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1, 4),
        "mAP@0.5": round(map50, 4),
        "mAP@0.5:0.95": round(map50_95, 4),
    }

    print("Overall Performance Metrics:")
    for k, v in metrics_summary.items():
        print(f"  {k}: {v}")
except Exception as e:
    print(f"Error extracting metrics: {e}")


# In[30]:


try:
    per_class_data = []
    for idx, cls_name in enumerate(class_names):
        per_class_data.append({
            "Class": cls_name,
            "Precision": round(eval_results.box.p[idx], 4) if idx < len(eval_results.box.p) else None,
            "Recall": round(eval_results.box.r[idx], 4) if idx < len(eval_results.box.r) else None,
            "mAP@0.5": round(eval_results.box.ap50[idx], 4) if idx < len(eval_results.box.ap50) else None,
            "mAP@0.5:0.95": round(eval_results.box.ap[idx], 4) if idx < len(eval_results.box.ap) else None,
        })

    per_class_df = pd.DataFrame(per_class_data)
    print("Per-Class Performance Metrics:")
    print(per_class_df.to_string(index=False))
except Exception as e:
    print(f"Error computing per-class metrics: {e}")


# In[31]:


confusion_matrix_path = run_dir / "confusion_matrix.png"
confusion_matrix_normalized_path = run_dir / "confusion_matrix_normalized.png"

for title, path in [("Confusion Matrix", confusion_matrix_path),
                     ("Normalized Confusion Matrix", confusion_matrix_normalized_path)]:
    if path.exists():
        img = plt.imread(path)
        plt.figure(figsize=(8, 7), dpi=150)
        plt.imshow(img)
        plt.title(title, fontsize=13, fontweight="bold")
        plt.axis("off")
        plt.tight_layout()
        plt.show()
    else:
        print(f"{title} not found at {path}")


# In[32]:


from sklearn.metrics import classification_report

def collect_val_predictions(model, img_dir: Path, label_dir: Path, conf_thresh=0.25):
    """Collect predicted vs ground-truth class labels per image (image-level, majority class)."""
    y_true, y_pred = [], []

    for img_path in img_dir.iterdir():
        if img_path.suffix.lower() not in image_exts:
            continue

        label_path = label_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue

        with open(label_path, "r") as f:
            gt_classes = [int(line.split()[0]) for line in f if line.strip()]
        if not gt_classes:
            continue
        true_cls = max(set(gt_classes), key=gt_classes.count)  # majority class in image

        result = model.predict(str(img_path), conf=conf_thresh, verbose=False)[0]
        if len(result.boxes.cls) > 0:
            pred_cls = int(result.boxes.cls[0].item())
        else:
            pred_cls = -1  # no detection

        y_true.append(true_cls)
        y_pred.append(pred_cls)

    return y_true, y_pred

val_img_dir = DATASET_PATH / "data" / "val" / "images"
val_label_dir = DATASET_PATH / "data" / "val" / "labels"

try:
    y_true, y_pred = collect_val_predictions(best_model, val_img_dir, val_label_dir)
    labels_present = sorted(set(y_true) | set(y_pred) - {-1})
    target_names = [class_names[i] for i in labels_present]

    report = classification_report(y_true, y_pred, labels=labels_present,
                                    target_names=target_names, zero_division=0)
    print("Classification Report (image-level, majority class):\n")
    print(report)
except Exception as e:
    print(f"Error generating classification report: {e}")


# In[33]:


try:
    performance_summary = {
        "Overall Precision": metrics_summary["Precision"],
        "Overall Recall": metrics_summary["Recall"],
        "Overall F1 Score": metrics_summary["F1 Score"],
        "mAP@0.5": metrics_summary["mAP@0.5"],
        "mAP@0.5:0.95": metrics_summary["mAP@0.5:0.95"],
        "Number of Classes Evaluated": len(class_names),
        "Validation Images Used": len(y_true),
    }

    print("Performance Evaluation Summary:")
    for k, v in performance_summary.items():
        print(f"  {k}: {v}")

    pd.DataFrame([performance_summary]).to_csv(RESULTS_DIR / "performance_summary.csv", index=False)
    print(f"\nSummary saved to: {RESULTS_DIR / 'performance_summary.csv'}")
except Exception as e:
    print(f"Error generating performance summary: {e}")


# # Inference

# In[34]:


test_img_dir = DATASET_PATH / "data" / "test" / "images"

try:
    sample_test_img = next(test_img_dir.glob("*.jpg"))
    result = best_model.predict(str(sample_test_img), conf=0.25, verbose=False)[0]

    print(f"Image: {sample_test_img.name}")
    print(f"Detections found: {len(result.boxes)}")
    for box in result.boxes:
        cls_id = int(box.cls.item())
        conf = box.conf.item()
        print(f"  Class: {class_names[cls_id]}, Confidence: {conf:.3f}")
except Exception as e:
    print(f"Error during single-image prediction: {e}")


# In[35]:


def draw_detections(image_path: Path, result, save_path: Path = None):
    img = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls.item())
        conf = box.conf.item()
        label = f"{class_names[cls_id]} {conf:.2f}"
        color = (255, 0, 0) if class_names[cls_id].lower() == "fire" else (128, 128, 128)

        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img_rgb, label, (x1, max(y1 - 8, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if save_path:
        cv2.imwrite(str(save_path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

    return img_rgb

annotated_img = draw_detections(sample_test_img, result,
                                 save_path=RESULTS_DIR / f"detection_{sample_test_img.name}")

plt.figure(figsize=(8, 6), dpi=150)
plt.imshow(annotated_img)
plt.title(f"Detection Result: {sample_test_img.name}", fontsize=12, fontweight="bold")
plt.axis("off")
plt.tight_layout()
plt.show()


# In[36]:


def predict_on_multiple_images(img_dir: Path, model, n_samples=6, conf=0.25):
    all_imgs = [f for f in img_dir.iterdir() if f.suffix.lower() in image_exts]
    sample_imgs = random.sample(all_imgs, min(n_samples, len(all_imgs)))

    results_list = []
    for img_path in sample_imgs:
        result = model.predict(str(img_path), conf=conf, verbose=False)[0]
        results_list.append((img_path, result))

    return results_list

batch_results = predict_on_multiple_images(test_img_dir, best_model, n_samples=6)
print(f"Ran inference on {len(batch_results)} test images.")


# In[37]:


try:
    n = len(batch_results)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), dpi=150)
    axes = axes.flatten() if n > 1 else [axes]

    for ax, (img_path, result) in zip(axes, batch_results):
        annotated = draw_detections(img_path, result)
        ax.imshow(annotated)
        ax.set_title(img_path.name, fontsize=9)
        ax.axis("off")

    # Hide any unused subplots
    for ax in axes[len(batch_results):]:
        ax.axis("off")

    plt.suptitle("Batch Inference Results on Test Images", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "batch_inference_results.png")
    plt.show()
except Exception as e:
    print(f"Error displaying batch results: {e}")


# In[38]:


localization_records = []
for img_path, result in batch_results:
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls_id = int(box.cls.item())
        conf = box.conf.item()
        localization_records.append({
            "image": img_path.name,
            "class": class_names[cls_id],
            "confidence": round(conf, 3),
            "x1": round(x1, 1), "y1": round(y1, 1),
            "x2": round(x2, 1), "y2": round(y2, 1),
        })

localization_df = pd.DataFrame(localization_records)
print("Object Localization Summary:")
print(localization_df.to_string(index=False))
localization_df.to_csv(RESULTS_DIR / "localization_summary.csv", index=False)


# In[39]:


detection_output_dir = RESULTS_DIR / "detections"
detection_output_dir.mkdir(exist_ok=True)

saved_count = 0
for img_path, result in batch_results:
    save_path = detection_output_dir / f"det_{img_path.name}"
    draw_detections(img_path, result, save_path=save_path)
    saved_count += 1

print(f"Saved {saved_count} annotated detection images to: {detection_output_dir}")


# # Real-Time Surveillance Detection

# In[41]:


# Update this path to your actual surveillance video file
VIDEO_PATH = DATASET_PATH / "surveillance_test_video.mp4"

try:
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {VIDEO_PATH}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video loaded: {VIDEO_PATH.name}")
    print(f"Resolution: {frame_width}x{frame_height}, Source FPS: {source_fps:.2f}, Total frames: {total_frames}")
except Exception as e:
    print(f"Error loading video: {e}")


# In[42]:


def generate_alert(detections, alert_log, frame_number, fps_source):
    """Generate an alert message if fire or smoke is detected in the frame."""
    timestamp_sec = frame_number / fps_source if fps_source > 0 else 0
    alerts_this_frame = []

    for cls_name, conf in detections:
        if cls_name.lower() in ("fire", "smoke"):
            message = (f"ALERT: {cls_name.upper()} detected at frame {frame_number} "
                       f"(t={timestamp_sec:.2f}s) with confidence {conf:.2f}")
            alerts_this_frame.append(message)
            alert_log.append({
                "frame": frame_number, "time_sec": round(timestamp_sec, 2),
                "class": cls_name, "confidence": round(conf, 3)
            })

    return alerts_this_frame

alert_log = []
print("Alert generation function defined.")


# In[43]:


output_video_path = RESULTS_DIR / "processed_surveillance_output.mp4"
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out_writer = cv2.VideoWriter(str(output_video_path), fourcc, source_fps, (frame_width, frame_height))

frame_number = 0
inference_times = []
processing_start = time.time()

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1
        t0 = time.time()
        result = best_model.predict(frame, conf=0.25, verbose=False)[0]
        inference_time = time.time() - t0
        inference_times.append(inference_time)

        detections_this_frame = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls.item())
            conf = box.conf.item()
            cls_name = class_names[cls_id]
            detections_this_frame.append((cls_name, conf))

            color = (0, 0, 255) if cls_name.lower() == "fire" else (128, 128, 128)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{cls_name} {conf:.2f}"
            cv2.putText(frame, label, (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        alerts = generate_alert(detections_this_frame, alert_log, frame_number, source_fps)
        for alert_msg in alerts:
            print(alert_msg)

        # Overlay live FPS on frame
        current_fps = 1.0 / inference_time if inference_time > 0 else 0
        cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        out_writer.write(frame)

    processing_end = time.time()
    print(f"\nProcessing completed: {frame_number} frames in {processing_end - processing_start:.2f}s")
except Exception as e:
    print(f"Error during video processing: {e}")
finally:
    cap.release()
    out_writer.release()


# In[44]:


try:
    avg_inference_time = np.mean(inference_times)
    avg_fps = 1.0 / avg_inference_time if avg_inference_time > 0 else 0

    print("Real-Time Performance Metrics:")
    print(f"  Total frames processed: {frame_number}")
    print(f"  Average inference time per frame: {avg_inference_time * 1000:.2f} ms")
    print(f"  Average FPS: {avg_fps:.2f}")
    print(f"  Total alerts generated: {len(alert_log)}")
except Exception as e:
    print(f"Error computing performance metrics: {e}")


# In[45]:


try:
    alert_df = pd.DataFrame(alert_log)
    alert_csv_path = RESULTS_DIR / "alert_log.csv"
    alert_df.to_csv(alert_csv_path, index=False)
    print(f"Alert log saved to: {alert_csv_path}")
    print(alert_df.head(10).to_string(index=False))
except Exception as e:
    print(f"Error saving alert log: {e}")


# In[46]:


from IPython.display import Video

try:
    print(f"Processed video saved at: {output_video_path}")
    display(Video(str(output_video_path), embed=True, width=640))
except Exception as e:
    print(f"Error displaying video inline: {e}")
    print("You can open the saved file directly from the results folder instead.")


# In[ ]:




