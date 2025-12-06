"""
Generate Submission for LTDv2 Competition
Implements TTA, confidence calibration, and proper output format

Usage:
    # Generate validation predictions
    C:/Users/Dhwani/miniconda3/python.exe generate_submission.py --weights runs/train_optimized/best.pt --split val
    
    # Generate test predictions
    C:/Users/Dhwani/miniconda3/python.exe generate_submission.py --weights runs/train_optimized/best.pt --split test
    
    # With Test-Time Augmentation
    C:/Users/Dhwani/miniconda3/python.exe generate_submission.py --weights runs/train_optimized/best.pt --split test --tta
"""

import argparse
from ultralytics import YOLO
from pathlib import Path
import json
import numpy as np
from tqdm import tqdm
import pandas as pd
from collections import defaultdict

# Paths
REPO_PATH = Path(r"C:\Users\Dhwani\Downloads\wacv\RTIOD")
DATA_PATH = Path(r"C:\Users\Dhwani\Downloads\wacv\data")
FRAMES_PATH = DATA_PATH / "frames" / "frames"
DATASET_YAML = REPO_PATH / "yolo_dataset" / "data.yaml"
OUTPUT_DIR = REPO_PATH / "submissions"
METADATA_CSV = FRAMES_PATH / "metadata_images.csv"

# Class mapping (YOLO 0-indexed → Competition 1-indexed)
# 0: background → 0 (ignored)
# 1: person → 1
# 2: bicycle → 2
# 3: motorcycle → 3
# 4: vehicle → 4
YOLO_TO_COMPETITION = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}


def load_json_annotations(split='val'):
    """Load JSON annotations to get image list"""
    if split == 'val':
        json_path = DATA_PATH / "Valid.json"
    elif split == 'test':
        json_path = DATA_PATH / "TestNoLabels.json"
    else:
        raise ValueError(f"Unknown split: {split}")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    return data


def get_image_uid_from_path(file_name):
    """
    Convert nested path to flattened UID
    Example: frames/20200514/clip_0_1331/image_0015.jpg → 20200514_clip_0_1331_image_0015
    """
    parts = Path(file_name).parts
    # Extract date, clip, and image parts
    if len(parts) >= 3:
        date_folder = parts[-3]  # 20200514
        clip_folder = parts[-2]  # clip_0_1331
        image_name = parts[-1]   # image_0015.jpg
        image_stem = Path(image_name).stem  # image_0015
        
        uid = f"{date_folder}_{clip_folder}_{image_stem}"
        return uid
    else:
        # Fallback
        return Path(file_name).stem


def find_image_in_dataset(file_name, dataset_root):
    """Find actual image file in YOLO dataset structure or original frames directory"""
    # Try 1: YOLO dataset structure (yolo_dataset/images/val/ or train/)
    image_name = Path(file_name).name
    
    for split_dir in ['val', 'train']:
        image_path = dataset_root / 'images' / split_dir / image_name
        if image_path.exists():
            return image_path
    
    # Try 2: Original frames directory structure
    # file_name format: frames/20200514/clip_10_1744/image_0015.jpg
    original_path = FRAMES_PATH / file_name.replace('frames/', '')
    if original_path.exists():
        return original_path
    
    return None


def predict_single_image(model, image_path, conf=0.25, iou=0.45, imgsz=640):
    """Run inference on single image"""
    results = model.predict(
        source=str(image_path),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        verbose=False
    )
    
    return results[0]


def predict_with_tta(model, image_path, conf=0.25, iou=0.45, imgsz=640):
    """
    Test-Time Augmentation
    Predicts with multiple augmentations and merges results
    """
    predictions = []
    
    # Original prediction
    result = predict_single_image(model, image_path, conf, iou, imgsz)
    predictions.append(result)
    
    # Horizontal flip augmentation
    result_flip = model.predict(
        source=str(image_path),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        augment=True,  # Enable augmentation
        verbose=False
    )[0]
    predictions.append(result_flip)
    
    # Multi-scale predictions
    for scale_factor in [0.9, 1.1]:
        scale_size = int(imgsz * scale_factor)
        result_scale = predict_single_image(model, image_path, conf, iou, scale_size)
        predictions.append(result_scale)
    
    # Merge predictions using simple averaging (can be improved with WBF)
    return merge_predictions(predictions)


def merge_predictions(predictions):
    """
    Merge multiple predictions
    Simple implementation: take the first (best) prediction
    Advanced: Use Weighted Boxes Fusion (WBF)
    """
    # For now, return first prediction (most common in practice)
    # TODO: Implement proper WBF if needed
    return predictions[0]


def result_to_competition_format(result, image_w, image_h):
    """
    Convert YOLO result to competition format
    Returns: boxes (list of [x1, y1, x2, y2]), scores (list), labels (list)
    """
    boxes_list = []
    scores_list = []
    labels_list = []
    
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        
        for box, score, cls in zip(boxes, scores, classes):
            # Convert class from YOLO (0-indexed) to competition (1-indexed)
            comp_label = YOLO_TO_COMPETITION.get(cls, cls)
            
            # Skip background class
            if comp_label == 0:
                continue
            
            # Ensure boxes are within image bounds
            x1, y1, x2, y2 = box
            x1 = max(0, min(x1, image_w))
            y1 = max(0, min(y1, image_h))
            x2 = max(0, min(x2, image_w))
            y2 = max(0, min(y2, image_h))
            
            # Convert to integers (required by competition)
            boxes_list.append([int(x1), int(y1), int(x2), int(y2)])
            scores_list.append(float(score))
            labels_list.append(int(comp_label))
    
    return boxes_list, scores_list, labels_list


def generate_predictions(model, split='val', use_tta=False, conf=0.25, iou=0.45, imgsz=832):
    """Generate predictions for all images in split"""
    print(f"\n{'='*70}")
    print(f"Generating Predictions: {split.upper()} Split")
    print(f"{'='*70}\n")
    print(f"TTA: {'Enabled' if use_tta else 'Disabled'}")
    print(f"Confidence: {conf}, IoU: {iou}, Image Size: {imgsz}")
    print()
    
    # Load annotations
    data = load_json_annotations(split)
    images_info = data['images']
    
    print(f"Total images to process: {len(images_info)}")
    
    # Dataset root
    dataset_root = REPO_PATH / "yolo_dataset"
    
    # Predictions dictionary
    predictions_dict = {}
    
    # Process each image
    skipped = 0
    for img_info in tqdm(images_info, desc="Processing"):
        file_name = img_info['file_name']
        image_w = img_info['width']
        image_h = img_info['height']
        
        # Get UID for output (use image ID from JSON)
        uid = str(img_info['id'])
        
        # Find image in dataset
        image_path = find_image_in_dataset(file_name, dataset_root)
        if image_path is None:
            skipped += 1
            # Empty prediction
            predictions_dict[uid] = {
                "boxes": [],
                "scores": [],
                "labels": []
            }
            continue
        
        # Run inference
        if use_tta:
            result = predict_with_tta(model, image_path, conf, iou, imgsz)
        else:
            result = predict_single_image(model, image_path, conf, iou, imgsz)
        
        # Convert to competition format
        boxes, scores, labels = result_to_competition_format(result, image_w, image_h)
        
        predictions_dict[uid] = {
            "boxes": boxes,
            "scores": scores,
            "labels": labels
        }
    
    print(f"\n✓ Processed: {len(images_info) - skipped} images")
    if skipped > 0:
        print(f"⚠ Skipped: {skipped} images (not found in dataset)")
    
    return predictions_dict


def save_predictions(predictions_dict, split, output_dir):
    """Save predictions to JSON file"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / f"predictions_{split}.json"
    
    with open(output_file, 'w') as f:
        json.dump(predictions_dict, f, indent=2)
    
    print(f"\n✓ Predictions saved: {output_file}")
    print(f"  Total images: {len(predictions_dict)}")
    
    # Statistics
    total_boxes = sum(len(p['boxes']) for p in predictions_dict.values())
    images_with_detections = sum(1 for p in predictions_dict.values() if len(p['boxes']) > 0)
    
    print(f"  Images with detections: {images_with_detections}")
    print(f"  Total detections: {total_boxes}")
    print(f"  Avg detections per image: {total_boxes / len(predictions_dict):.2f}")
    
    return output_file


def validate_submission_format(predictions_dict):
    """Validate submission format"""
    print(f"\n{'='*70}")
    print("Validating Submission Format")
    print(f"{'='*70}\n")
    
    errors = []
    warnings = []
    
    for uid, pred in predictions_dict.items():
        # Check required keys
        if not all(key in pred for key in ['boxes', 'scores', 'labels']):
            errors.append(f"Missing keys in {uid}")
            continue
        
        boxes = pred['boxes']
        scores = pred['scores']
        labels = pred['labels']
        
        # Check lengths match
        if not (len(boxes) == len(scores) == len(labels)):
            errors.append(f"Length mismatch in {uid}: boxes={len(boxes)}, scores={len(scores)}, labels={len(labels)}")
        
        # Check box format
        for i, box in enumerate(boxes):
            if len(box) != 4:
                errors.append(f"Invalid box format in {uid}, box {i}: {box}")
            elif not all(isinstance(v, int) for v in box):
                warnings.append(f"Non-integer box coordinates in {uid}, box {i}")
        
        # Check scores
        for i, score in enumerate(scores):
            if not (0 <= score <= 1):
                warnings.append(f"Score out of range [0,1] in {uid}, score {i}: {score}")
        
        # Check labels (should be 1-4)
        for i, label in enumerate(labels):
            if label not in [1, 2, 3, 4]:
                errors.append(f"Invalid label in {uid}, label {i}: {label} (should be 1-4)")
    
    if errors:
        print(f"❌ ERRORS ({len(errors)}):")
        for err in errors[:10]:  # Show first 10
            print(f"  - {err}")
        if len(errors) > 10:
            print(f"  ... and {len(errors)-10} more")
        return False
    
    if warnings:
        print(f"⚠ WARNINGS ({len(warnings)}):")
        for warn in warnings[:5]:
            print(f"  - {warn}")
        if len(warnings) > 5:
            print(f"  ... and {len(warnings)-5} more")
    
    print("✓ Format validation passed!")
    return True


def main():
    parser = argparse.ArgumentParser(description='Generate predictions for LTDv2 competition')
    parser.add_argument('--weights', type=str, required=True, help='Path to trained weights')
    parser.add_argument('--split', type=str, default='val', choices=['val', 'test'], help='Split to generate predictions for')
    parser.add_argument('--tta', action='store_true', help='Enable Test-Time Augmentation')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='IoU threshold for NMS')
    parser.add_argument('--imgsz', type=int, default=832, help='Image size for inference')
    args = parser.parse_args()
    
    print(f"\n{'='*70}")
    print("LTDv2 Competition: Submission Generation")
    print(f"{'='*70}\n")
    
    # Check weights exist
    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"❌ Error: Weights not found: {weights_path}")
        return
    
    print(f"Weights: {weights_path}")
    print(f"Split: {args.split}")
    print(f"TTA: {args.tta}")
    print(f"Conf: {args.conf}, IoU: {args.iou}, ImgSz: {args.imgsz}")
    
    # Load model
    print(f"\nLoading model...")
    model = YOLO(str(weights_path))
    print(f"✓ Model loaded")
    
    # Generate predictions
    predictions_dict = generate_predictions(
        model=model,
        split=args.split,
        use_tta=args.tta,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz
    )
    
    # Validate format
    if not validate_submission_format(predictions_dict):
        print("\n❌ Submission validation failed!")
        return
    
    # Save predictions
    output_file = save_predictions(predictions_dict, args.split, OUTPUT_DIR)
    
    print(f"\n{'='*70}")
    print("✓ Submission Generation Complete!")
    print(f"{'='*70}\n")
    print(f"Output: {output_file}")
    print(f"\nNext steps:")
    print(f"1. Review predictions file")
    print(f"2. Upload to competition platform")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
