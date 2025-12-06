import json
import shutil
from pathlib import Path
from tqdm import tqdm

## Config
REPO_PATH = Path(r"C:/Users/Dhwani/Downloads/wacv/RTIOD")
DATA_PATH = Path(r"C:/Users/Dhwani/Downloads/wacv/data")
FRAMES_PATH = DATA_PATH / "frames" / "frames"

OUTPUT_PATH = REPO_PATH / "yolo_dataset"
IMAGES_TRAIN = OUTPUT_PATH / "images" / "train"
IMAGES_VAL = OUTPUT_PATH / "images" / "val"
LABELS_TRAIN = OUTPUT_PATH / "labels" / "train"
LABELS_VAL = OUTPUT_PATH / "labels" / "val"

def verify_paths():
    print(f"\n{'='*70}\nVerifying Paths\n{'='*70}")
    paths_to_check = {
        "Repository": REPO_PATH,
        "Data folder": DATA_PATH,
        "Frames folder": FRAMES_PATH,
        "Train JSON": DATA_PATH / "train.json",
        "Valid JSON": DATA_PATH / "valid.json",
    }
    all_exist = True
    for name, path in paths_to_check.items():
        exists = path.exists()
        status = "✓" if exists else "✗"
        print(f"{status} {name}: {path}")
        if not exists: all_exist = False
    if not all_exist:
        print("\n❌ Error: Please check your paths above.")
        return False
    
    # Quick check: verify at least one date folder exists
    date_folders = list(FRAMES_PATH.glob("*/"))
    print(f"\n✓ Found {len(date_folders)} date folders in frames directory")
    return True

def find_img_path(relative_path):
    """
    Find image using relative path from the file_name field.
    Example: 'frames/20200514/clip_22_2307/image_0015.jpg'
    """
    # Remove 'frames/' prefix if present (since FRAMES_PATH already points to frames/frames/)
    if relative_path.startswith('frames/'):
        relative_path = relative_path[7:]  # Remove 'frames/' prefix
    
    # Construct full path
    full_path = FRAMES_PATH / relative_path
    
    if full_path.exists():
        return full_path
    
    # Fallback: try without removing prefix
    alt_path = DATA_PATH / relative_path
    if alt_path.exists():
        return alt_path
    
    return None

def convert_coco_to_yolo(json_path, output_images_dir, output_labels_dir):
    print(f"\nProcessing: {json_path.name}\nOutput images: {output_images_dir}\nOutput labels: {output_labels_dir}")
    output_images_dir.mkdir(parents=True, exist_ok=True)
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading COCO annotations...")
    with open(json_path, 'r') as f: coco_data = json.load(f)
    print(f"\nCategories in dataset:")
    cat_id_to_idx = {}
    for idx, cat in enumerate(coco_data['categories']):
        cat_id_to_idx[cat['id']] = idx
        print(f"  COCO ID {cat['id']}: {cat['name']} -> YOLO class {idx}")
    images_info = {img['id']: img for img in coco_data['images']}
    annotations_by_image = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(ann)

    print(f"\nTotal images: {len(images_info)}")
    processed = skipped = 0
    skipped_files = []
    
    for img_id, img_info in tqdm(images_info.items(), desc="Converting"):
        # Use the full relative path from file_name
        file_name = img_info['file_name']
        img_width, img_height = img_info['width'], img_info['height']
        
        src_img_path = find_img_path(file_name)
        if not src_img_path:
            skipped += 1
            if skipped <= 10:  # Log first 10 missing files
                skipped_files.append(file_name)
            continue
        
        # Use unique naming: include date and clip info to avoid collisions
        # Extract: 20200514/clip_22_2307/image_0015.jpg -> 20200514_clip_22_2307_image_0015.jpg
        unique_filename = file_name.replace('frames/', '').replace('/', '_').replace('\\', '_')
        dst_img_path = output_images_dir / unique_filename
        shutil.copy2(src_img_path, dst_img_path)
        yolo_annotations = []
        if img_id in annotations_by_image:
            for ann in annotations_by_image[img_id]:
                x_min, y_min, bbox_w, bbox_h = ann['bbox']
                x_center = (x_min + bbox_w / 2) / img_width
                y_center = (y_min + bbox_h / 2) / img_height
                norm_w = bbox_w / img_width
                norm_h = bbox_h / img_height
                class_id = cat_id_to_idx[ann['category_id']]
                yolo_annotations.append(
                    f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}"
                )
        label_path = output_labels_dir / f"{Path(unique_filename).stem}.txt"
        with open(label_path, 'w') as f:
            f.write('\n'.join(yolo_annotations))
        processed += 1
    
    print(f"\n✓ Processed: {processed} images")
    if skipped > 0:
        print(f"⚠ Skipped: {skipped} images (not found)")
        if skipped_files:
            print(f"\nFirst {len(skipped_files)} missing files:")
            for f in skipped_files:
                print(f"  - {f}")
    return processed

def create_data_yaml():
    with open(DATA_PATH / "train.json", 'r') as f: train_data = json.load(f)
    categories = sorted(train_data['categories'], key=lambda x: x['id'])
    class_names = [cat['name'] for cat in categories]
    yaml_content = f"""# LTDv2 Thermal Object Detection Dataset
path: {OUTPUT_PATH.absolute().as_posix()}
train: images/train
val: images/val
nc: {len(class_names)}
names: {class_names}
"""
    yaml_path = OUTPUT_PATH / "data.yaml"
    with open(yaml_path, 'w') as f: f.write(yaml_content)
    print("\n✓ Created", yaml_path)
    print("Class mapping:")
    for i, name in enumerate(class_names): print(f"  {i}: {name}")
    return yaml_path

def main():
    print("\n" + "="*70 + "\nLTDv2 Dataset Preparation for YOLOv8\n" + "="*70)
    if not verify_paths(): return
    print("\n" + "="*70 + "\nConverting Training Data\n" + "="*70)
    train_count = convert_coco_to_yolo(DATA_PATH / "train.json", IMAGES_TRAIN, LABELS_TRAIN)
    print("\n" + "="*70 + "\nConverting Validation Data\n" + "="*70)
    val_count = convert_coco_to_yolo(DATA_PATH / "valid.json", IMAGES_VAL, LABELS_VAL)
    print("\n" + "="*70 + "\nCreating YOLO Configuration\n" + "="*70)
    yaml_path = create_data_yaml()
    print("\n" + "="*70 + "\n✓ Dataset Preparation Complete!\n" + "="*70)
    print("Dataset Statistics:")
    print(f"  Training images: {train_count}")
    print(f"  Validation images: {val_count}")
    print(f"  Total images: {train_count + val_count}\n")
    print(f"Dataset location: {OUTPUT_PATH}")
    print(f"Config file: {yaml_path}")
    print("\n" + "="*70 + "\nNext Steps:\n" + "="*70)
    print("1. Review structure at:", OUTPUT_PATH)
    print(f"2. Train YOLOv8 with:\n   yolo detect train data={yaml_path} model=yolov8m.pt epochs=50 imgsz=640")
    print("="*70)

if __name__ == '__main__':
    main()
