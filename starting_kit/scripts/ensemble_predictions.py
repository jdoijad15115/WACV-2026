"""
Ensemble Multiple Models with Weighted Boxes Fusion (WBF)
Combines predictions from multiple models for better accuracy

Usage:
    C:/Users/Dhwani/miniconda3/python.exe ensemble_predictions.py \
        --weights model1.pt model2.pt model3.pt \
        --split test \
        --output ensemble_predictions.json
"""

import argparse
import json
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
from collections import defaultdict

# Paths
REPO_PATH = Path(r"C:\Users\Dhwani\Downloads\wacv\RTIOD")
DATA_PATH = Path(r"C:\Users\Dhwani\Downloads\wacv\data")
DATASET_YAML = REPO_PATH / "yolo_dataset" / "data.yaml"
OUTPUT_DIR = REPO_PATH / "submissions"

# Class mapping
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
    """Convert nested path to flattened UID"""
    parts = Path(file_name).parts
    if len(parts) >= 3:
        date_folder = parts[-3]
        clip_folder = parts[-2]
        image_name = parts[-1]
        image_stem = Path(image_name).stem
        uid = f"{date_folder}_{clip_folder}_{image_stem}"
        return uid
    else:
        return Path(file_name).stem


def find_image_in_dataset(file_name, dataset_root):
    """Find actual image file in YOLO dataset structure"""
    image_name = Path(file_name).name
    
    for split_dir in ['val', 'train']:
        image_path = dataset_root / 'images' / split_dir / image_name
        if image_path.exists():
            return image_path
    
    return None


def nms_boxes(boxes, scores, iou_threshold=0.5):
    """Non-Maximum Suppression"""
    if len(boxes) == 0:
        return []
    
    boxes = np.array(boxes)
    scores = np.array(scores)
    
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return keep


def weighted_boxes_fusion(predictions_list, weights=None, iou_threshold=0.5, conf_threshold=0.001):
    """
    Simple Weighted Boxes Fusion
    predictions_list: list of (boxes, scores, labels) for each model
    """
    if weights is None:
        weights = [1.0] * len(predictions_list)
    
    # Normalize weights
    weights = np.array(weights) / sum(weights)
    
    # Collect all boxes
    all_boxes = []
    all_scores = []
    all_labels = []
    all_weights = []
    
    for i, (boxes, scores, labels) in enumerate(predictions_list):
        for box, score, label in zip(boxes, scores, labels):
            if score >= conf_threshold:
                all_boxes.append(box)
                all_scores.append(score * weights[i])
                all_labels.append(label)
                all_weights.append(weights[i])
    
    if len(all_boxes) == 0:
        return [], [], []
    
    # Group by class
    class_predictions = defaultdict(lambda: {'boxes': [], 'scores': [], 'indices': []})
    for idx, (box, score, label) in enumerate(zip(all_boxes, all_scores, all_labels)):
        class_predictions[label]['boxes'].append(box)
        class_predictions[label]['scores'].append(score)
        class_predictions[label]['indices'].append(idx)
    
    # NMS per class
    final_boxes = []
    final_scores = []
    final_labels = []
    
    for label, preds in class_predictions.items():
        if len(preds['boxes']) == 0:
            continue
        
        keep_indices = nms_boxes(preds['boxes'], preds['scores'], iou_threshold)
        
        for idx in keep_indices:
            final_boxes.append(preds['boxes'][idx])
            final_scores.append(preds['scores'][idx])
            final_labels.append(label)
    
    return final_boxes, final_scores, final_labels


def predict_single_model(model, image_path, conf=0.001, iou=0.45, imgsz=640):
    """Get predictions from single model"""
    result = model.predict(
        source=str(image_path),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        verbose=False
    )[0]
    
    boxes_list = []
    scores_list = []
    labels_list = []
    
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        
        for box, score, cls in zip(boxes, scores, classes):
            comp_label = YOLO_TO_COMPETITION.get(cls, cls)
            if comp_label == 0:
                continue
            
            boxes_list.append([float(box[0]), float(box[1]), float(box[2]), float(box[3])])
            scores_list.append(float(score))
            labels_list.append(int(comp_label))
    
    return boxes_list, scores_list, labels_list


def ensemble_models(weights_paths, split='test', model_weights=None, conf=0.001, iou=0.5, imgsz=640):
    """Generate ensemble predictions"""
    print(f"\n{'='*70}")
    print(f"Ensemble Prediction: {len(weights_paths)} models")
    print(f"{'='*70}\n")
    
    # Load all models
    models = []
    for weight_path in weights_paths:
        print(f"Loading: {weight_path}")
        model = YOLO(str(weight_path))
        models.append(model)
    
    print(f"✓ Loaded {len(models)} models\n")
    
    # Load annotations
    data = load_json_annotations(split)
    images_info = data['images']
    
    print(f"Processing {len(images_info)} images...")
    
    dataset_root = REPO_PATH / "yolo_dataset"
    predictions_dict = {}
    skipped = 0
    
    for img_info in tqdm(images_info, desc="Ensembling"):
        file_name = img_info['file_name']
        image_w = img_info['width']
        image_h = img_info['height']
        uid = get_image_uid_from_path(file_name)
        
        image_path = find_image_in_dataset(file_name, dataset_root)
        if image_path is None:
            skipped += 1
            predictions_dict[uid] = {"boxes": [], "scores": [], "labels": []}
            continue
        
        # Get predictions from all models
        all_predictions = []
        for model in models:
            boxes, scores, labels = predict_single_model(model, image_path, conf, iou, imgsz)
            all_predictions.append((boxes, scores, labels))
        
        # Weighted Boxes Fusion
        fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
            all_predictions, 
            weights=model_weights,
            iou_threshold=0.5,
            conf_threshold=0.001
        )
        
        # Clip to image bounds and convert to integers
        final_boxes = []
        final_scores = []
        final_labels = []
        
        for box, score, label in zip(fused_boxes, fused_scores, fused_labels):
            x1 = max(0, min(int(box[0]), image_w))
            y1 = max(0, min(int(box[1]), image_h))
            x2 = max(0, min(int(box[2]), image_w))
            y2 = max(0, min(int(box[3]), image_h))
            
            if x2 > x1 and y2 > y1:  # Valid box
                final_boxes.append([x1, y1, x2, y2])
                final_scores.append(float(score))
                final_labels.append(int(label))
        
        predictions_dict[uid] = {
            "boxes": final_boxes,
            "scores": final_scores,
            "labels": final_labels
        }
    
    print(f"\n✓ Processed: {len(images_info) - skipped} images")
    if skipped > 0:
        print(f"⚠ Skipped: {skipped} images")
    
    return predictions_dict


def main():
    parser = argparse.ArgumentParser(description='Ensemble multiple models')
    parser.add_argument('--weights', nargs='+', required=True, help='Paths to model weights')
    parser.add_argument('--split', type=str, default='test', choices=['val', 'test'])
    parser.add_argument('--model-weights', nargs='+', type=float, help='Weights for each model (optional)')
    parser.add_argument('--conf', type=float, default=0.001, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.5, help='IoU threshold for WBF')
    parser.add_argument('--imgsz', type=int, default=832, help='Image size')
    parser.add_argument('--output', type=str, default='ensemble_predictions.json', help='Output filename')
    args = parser.parse_args()
    
    print(f"\n{'='*70}")
    print("Weighted Boxes Fusion Ensemble")
    print(f"{'='*70}\n")
    print(f"Models: {len(args.weights)}")
    for i, w in enumerate(args.weights):
        print(f"  {i+1}. {w}")
    
    if args.model_weights:
        print(f"\nModel weights: {args.model_weights}")
    else:
        print(f"\nModel weights: Equal (1/{len(args.weights)} each)")
    
    # Ensemble
    predictions_dict = ensemble_models(
        weights_paths=args.weights,
        split=args.split,
        model_weights=args.model_weights,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz
    )
    
    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / args.output
    
    with open(output_file, 'w') as f:
        json.dump(predictions_dict, f, indent=2)
    
    print(f"\n{'='*70}")
    print("✓ Ensemble Complete!")
    print(f"{'='*70}\n")
    print(f"Output: {output_file}")
    print(f"Total images: {len(predictions_dict)}")
    
    total_boxes = sum(len(p['boxes']) for p in predictions_dict.values())
    images_with_detections = sum(1 for p in predictions_dict.values() if len(p['boxes']) > 0)
    
    print(f"Images with detections: {images_with_detections}")
    print(f"Total detections: {total_boxes}")
    print(f"Avg detections/image: {total_boxes / len(predictions_dict):.2f}")


if __name__ == '__main__':
    main()
