"""
Train YOLOv8-Medium in parallel with Large model
Run this in a SECOND terminal while Large model trains

Usage:
    C:/Users/Dhwani/miniconda3/python.exe train_medium_parallel.py
"""

from ultralytics import YOLO
import torch
from pathlib import Path

# Paths
REPO_PATH = Path(r"C:\Users\Dhwani\Downloads\wacv\RTIOD")
DATASET_YAML = REPO_PATH / "yolo_dataset" / "data.yaml"
OUTPUT_DIR = REPO_PATH / "runs" / "train_medium"


def main():
    print(f"\n{'='*70}")
    print("Training YOLOv8-Medium (Parallel)")
    print(f"{'='*70}\n")

    # Check GPU
    if torch.cuda.is_available():
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB\n")
    else:
        print("❌ No CUDA GPU detected!")
        exit(1)

    # Load model
    print("Loading YOLOv8-Medium...")
    model = YOLO('yolov8m.pt')

# Training configuration (optimized for parallel training)
print("\nStarting training...")
print("Configuration:")
print("  Model: YOLOv8-Medium")
print("  Epochs: 50 (30@640px + 20@832px)")
print("  Batch: 32 (lighter than Large)")
print("  Expected time: ~12-16 hours\n")

# Phase 1: 640px
print(f"\n{'='*70}")
print("Phase 1/2: Training at 640px (30 epochs)")
print(f"{'='*70}\n")

results1 = model.train(
    data=str(DATASET_YAML),
    epochs=30,
    imgsz=640,
    batch=32,
    device=0,
    project=str(OUTPUT_DIR),
    name='yolov8m_scale640',
    
    # Optimized hyperparameters
    optimizer='AdamW',
    lr0=0.002,
    lrf=0.001,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    
    # Augmentation
    hsv_h=0.003,
    hsv_s=0.3,
    hsv_v=0.6,
    degrees=10.0,
    translate=0.2,
    scale=0.8,
    shear=3.0,
    perspective=0.0001,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.2,
    copy_paste=0.3,
    erasing=0.4,
    
    # Loss weights
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    # Training settings
    patience=20,
    save=True,
    save_period=5,
    workers=8,
    verbose=True,
    seed=42,
    val=True,
    plots=True,
    close_mosaic=5,
    amp=True,
)

# Phase 2: 832px fine-tuning
print(f"\n{'='*70}")
print("Phase 2/2: Fine-tuning at 832px (20 epochs)")
print(f"{'='*70}\n")

results2 = model.train(
    data=str(DATASET_YAML),
    epochs=20,
    imgsz=832,
    batch=16,  # Smaller batch for larger images
    device=0,
    project=str(OUTPUT_DIR),
    name='yolov8m_scale832',
    resume=True,
    
    # Same hyperparameters
    optimizer='AdamW',
    lr0=0.001,  # Lower LR for fine-tuning
    lrf=0.0001,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=0,
    
    # Augmentation
    hsv_h=0.003,
    hsv_s=0.3,
    hsv_v=0.6,
    degrees=10.0,
    translate=0.2,
    scale=0.8,
    shear=3.0,
    perspective=0.0001,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.2,
    copy_paste=0.3,
    erasing=0.4,
    
    # Loss weights
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    # Training settings
    patience=15,
    save=True,
    save_period=5,
    workers=8,
    verbose=True,
    seed=42,
    val=True,
    plots=True,
    close_mosaic=5,
    amp=True,
)

    print(f"\n{'='*70}")
    print("✓ YOLOv8-Medium Training Complete!")
    print(f"{'='*70}\n")
    print(f"Best weights: {OUTPUT_DIR / 'yolov8m_scale832' / 'weights' / 'best.pt'}")
    print("\nNext step: Ensemble with Large model using ensemble_predictions.py")


if __name__ == '__main__':
    main()
