"""
24-Hour Conservative Training - Incremental Improvement on 0.49 Baseline
Strategy: Keep what works, add small proven improvements
Target: 0.50-0.52 (realistic +1-3% gain)
"""

import torch
from ultralytics import YOLO
from pathlib import Path
import json
import time
import shutil
from datetime import datetime
import subprocess
import sys

# Paths
REPO_PATH = Path(r"C:\Users\Dhwani\Downloads\wacv\RTIOD")
DATASET_YAML = REPO_PATH / "yolo_dataset" / "data.yaml"
PRETRAINED_WEIGHTS = REPO_PATH / "starting_kit" / "scripts" / "yolov8m.pt"

# Your first successful model (if available for fine-tuning)
BASELINE_MODEL = REPO_PATH / "runs" / "train_optimized" / "yolov8m_scale640" / "weights" / "best.pt"


def get_24h_config():
    """
    Conservative config based on what worked (0.49)
    Changes from first approach:
    1. Slightly more epochs (10 vs 7) for better convergence
    2. Moderate augmentation increase (not extreme)
    3. Better early stopping
    """
    
    # Class weights from first successful run
    class_counts = {
        'person': 2194839,
        'vehicle': 269078,
        'bicycle': 100734,
        'motorcycle': 12005
    }
    
    total = sum(class_counts.values())
    class_weights = {
        cls: total / (len(class_counts) * count) 
        for cls, count in class_counts.items()
    }
    
    print("\n" + "="*70)
    print("Class Weighting Strategy (Same as 0.49 baseline)")
    print("="*70)
    for cls, weight in class_weights.items():
        print(f"{cls:12s}: {weight:8.3f}× (count: {class_counts[cls]:,})")
    print("="*70 + "\n")
    
    config = {
        # Model
        'model_size': 'm',  # Same as baseline
        'imgsz': 640,       # Same as baseline (don't change resolution)
        'epochs': 10,       # Slightly more than baseline's 7
        'batch': 16,        # Same as baseline
        'device': 0,
        
        # Learning rate - slightly lower for fine-tuning
        'lr0': 0.005,       # Baseline used 0.01, we go lower for stability
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        
        # Augmentation - MODERATE increase from baseline
        'hsv_h': 0.015,     # Baseline
        'hsv_s': 0.5,       # Baseline  
        'hsv_v': 0.4,       # Baseline
        'degrees': 5.0,     # Baseline
        'translate': 0.1,   # Baseline
        'scale': 0.3,       # Baseline
        'shear': 2.0,       # Baseline
        'perspective': 0.0, # Baseline
        'flipud': 0.0,      # Baseline
        'fliplr': 0.5,      # Baseline
        'mosaic': 1.0,      # Keep
        'mixup': 0.1,       # Small increase from 0 (proven to help)
        'copy_paste': 0.2,  # Small increase (helps rare classes)
        
        # Regularization - slightly stronger
        'dropout': 0.05,    # Small dropout to prevent overfitting
        'label_smoothing': 0.05,  # Gentle smoothing
        
        # Early stopping - stricter than before
        'patience': 5,      # Stop earlier if no improvement
        
        # Optimization
        'optimizer': 'SGD',
        'close_mosaic': 2,  # Disable mosaic last 2 epochs for fine-tuning
        'amp': True,
        'cache': False,     # No disk cache
        'workers': 8,
        'project': str(REPO_PATH / 'runs' / 'train_24h'),
        'name': f'yolov8m_conservative_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        'exist_ok': True,
        'pretrained': True,
        'verbose': True,
        'save': True,
        'save_period': -1,
        'plots': True,
        'val': True,
    }
    
    return config, class_weights


def create_class_weighted_yaml(weights_dict):
    """
    Create temporary data.yaml with class weights
    YOLOv8 doesn't support direct class weights, but we document them
    """
    import yaml
    
    with open(DATASET_YAML, 'r') as f:
        data = yaml.safe_load(f)
    
    # Add class weights as metadata (for documentation)
    data['class_weights'] = {
        'person': weights_dict['person'],
        'bicycle': weights_dict['bicycle'],
        'motorcycle': weights_dict['motorcycle'],
        'vehicle': weights_dict['vehicle']
    }
    
    weighted_yaml = DATASET_YAML.parent / 'data_weighted.yaml'
    with open(weighted_yaml, 'w') as f:
        yaml.dump(data, f)
    
    return weighted_yaml


def train_conservative_model(config, use_baseline=False):
    """
    Train with conservative improvements
    
    Args:
        config: Training configuration
        use_baseline: If True, fine-tune from your 0.49 model
    """
    
    print("\n" + "="*70)
    print("24-Hour Conservative Training")
    print("="*70)
    print(f"Strategy: {'Fine-tune from 0.49 model' if use_baseline else 'Train from pretrained'}")
    print(f"Target: 0.50-0.52 (+1-3% over baseline)")
    print(f"Time budget: ~18-20 hours (with 4-hour buffer)")
    print("="*70 + "\n")
    
    # Choose starting weights
    if use_baseline and BASELINE_MODEL.exists():
        print(f"✓ Using baseline model: {BASELINE_MODEL}")
        model = YOLO(str(BASELINE_MODEL))
    else:
        print(f"✓ Using pretrained weights: {PRETRAINED_WEIGHTS}")
        model = YOLO(str(PRETRAINED_WEIGHTS))
    
    # Start training
    start_time = time.time()
    
    print("\n" + "="*70)
    print("Starting Training...")
    print("="*70 + "\n")
    
    results = model.train(
        data=str(DATASET_YAML),
        **config
    )
    
    elapsed = time.time() - start_time
    print(f"\n✓ Training completed in {elapsed/3600:.1f} hours")
    
    return model, results


def generate_predictions_with_tta(weights_path, output_name="predictions_conservative"):
    """Generate predictions with TTA"""
    
    print("\n" + "="*70)
    print("Generating Test Predictions with TTA")
    print("="*70 + "\n")
    
    cmd = [
        sys.executable,
        str(REPO_PATH / "starting_kit" / "scripts" / "generate_submission.py"),
        "--weights", str(weights_path),
        "--split", "test",
        "--tta",  # Use TTA this time (we have buffer)
        "--conf", "0.01",  # Moderate confidence (not too low)
        "--imgsz", "640"
    ]
    
    subprocess.run(cmd, check=True)
    
    # Rename output
    pred_file = REPO_PATH / "submissions" / "predictions_test.json"
    new_name = REPO_PATH / "submissions" / f"{output_name}.json"
    
    if pred_file.exists():
        shutil.copy(pred_file, new_name)
        print(f"✓ Predictions saved: {new_name}")
    
    return new_name


def main():
    print("\n" + "="*70)
    print("WACV LTDv2 - 24-Hour Conservative Improvement")
    print("="*70 + "\n")
    
    # Check GPU
    if not torch.cuda.is_available():
        print("❌ No GPU detected!")
        return
    
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"✓ GPU: {gpu_name} ({gpu_memory:.1f} GB)")
    print(f"✓ PyTorch: {torch.__version__}")
    print(f"✓ CUDA: {torch.version.cuda}\n")
    
    # Get config
    config, class_weights = get_24h_config()
    
    # Create weighted yaml (for documentation)
    weighted_yaml = create_class_weighted_yaml(class_weights)
    print(f"✓ Created weighted data config: {weighted_yaml}\n")
    
    # Decision: Fine-tune or train fresh?
    use_baseline = BASELINE_MODEL.exists()
    
    if use_baseline:
        response = input("Found baseline model (0.49). Fine-tune from it? (y/n): ")
        use_baseline = response.lower() == 'y'
    
    # Train
    model, results = train_conservative_model(config, use_baseline)
    
    # Get best weights
    run_dir = Path(config['project']) / config['name']
    best_weights = run_dir / "weights" / "best.pt"
    
    if not best_weights.exists():
        print("❌ Best weights not found!")
        return
    
    print(f"\n✓ Best weights: {best_weights}")
    
    # Check if we have time for TTA
    print("\n" + "="*70)
    print("Next Step: Generate Predictions")
    print("="*70)
    print("Options:")
    print("1. With TTA (recommended, +1-2%, ~3-4 hours at 640px)")
    print("2. Without TTA (faster, ~1.5 hours)")
    print("\nNote: TTA at 640px is much faster than at 832px")
    
    response = input("\nUse TTA? (y/n): ")
    
    if response.lower() == 'y':
        pred_file = generate_predictions_with_tta(best_weights)
    else:
        # Generate without TTA
        cmd = [
            sys.executable,
            str(REPO_PATH / "starting_kit" / "scripts" / "generate_submission.py"),
            "--weights", str(best_weights),
            "--split", "test",
            "--conf", "0.01",
            "--imgsz", "640"
        ]
        subprocess.run(cmd, check=True)
        pred_file = REPO_PATH / "submissions" / "predictions_test.json"
    
    print("\n" + "="*70)
    print("✓ TRAINING AND PREDICTION COMPLETE!")
    print("="*70)
    print(f"\nBest weights: {best_weights}")
    print(f"Predictions: {pred_file}")
    print("\nExpected score: 0.50-0.52 (conservative estimate)")
    print("\nNext steps:")
    print("1. Package submission: python package_submission.py")
    print("2. Upload to CodaBench")
    print("3. Compare with baseline (0.49)")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
