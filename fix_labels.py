#!/usr/bin/env python
"""
Fix YOLO label files - corrects common issues:
1. Invalid class IDs (remaps or removes)
2. Coordinates out of bounds (clips to 0-1)
3. Missing label files
4. Format validation
"""
import os
from pathlib import Path

def fix_label_file(label_path, num_classes=2, remove_invalid=True):
    """
    Fix a single label file
    
    Args:
        label_path: Path to label file
        num_classes: Number of classes (default 2)
        remove_invalid: If True, remove invalid class IDs; if False, remap to valid range
    
    Returns:
        tuple: (fixed_count, removed_count, errors)
    """
    fixed_count = 0
    removed_count = 0
    errors = []
    
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        valid_lines = []
        
        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) != 5:
                errors.append(f"Line {line_num}: Invalid format (expected 5 values, got {len(parts)})")
                continue
            
            try:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # Check class ID
                if class_id < 0 or class_id >= num_classes:
                    if remove_invalid:
                        removed_count += 1
                        continue  # Skip this line
                    else:
                        # Remap to valid range (modulo)
                        class_id = class_id % num_classes
                        fixed_count += 1
                
                # Fix coordinates out of bounds
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                width = max(0.0, min(1.0, width))
                height = max(0.0, min(1.0, height))
                
                # Check if bounding box is valid (width and height > 0)
                if width <= 0 or height <= 0:
                    removed_count += 1
                    continue
                
                # Check if box is within image bounds
                x_min = x_center - width / 2
                x_max = x_center + width / 2
                y_min = y_center - height / 2
                y_max = y_center + height / 2
                
                if x_min < 0 or x_max > 1 or y_min < 0 or y_max > 1:
                    # Clip coordinates
                    if x_min < 0:
                        x_center = width / 2
                    if x_max > 1:
                        x_center = 1 - width / 2
                    if y_min < 0:
                        y_center = height / 2
                    if y_max > 1:
                        y_center = 1 - height / 2
                    fixed_count += 1
                
                valid_lines.append(f"{class_id} {x_center:.10f} {y_center:.10f} {width:.10f} {height:.10f}\n")
                
            except ValueError as e:
                errors.append(f"Line {line_num}: Invalid number format - {e}")
                continue
        
        # Write fixed labels back
        with open(label_path, 'w') as f:
            f.writelines(valid_lines)
        
        return fixed_count, removed_count, errors
    
    except Exception as e:
        errors.append(f"Error processing file: {e}")
        return fixed_count, removed_count, errors


def find_missing_labels(images_dir, labels_dir):
    """Find images without corresponding label files"""
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    
    missing = []
    image_files = list(images_path.glob('*.jpg')) + list(images_path.glob('*.png'))
    
    for img_file in image_files:
        label_file = labels_path / (img_file.stem + '.txt')
        if not label_file.exists():
            missing.append(img_file.name)
    
    return missing


def find_orphan_labels(images_dir, labels_dir):
    """Find label files without corresponding images"""
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    
    orphans = []
    label_files = list(labels_path.glob('*.txt'))
    
    for label_file in label_files:
        # Check for both .jpg and .png
        jpg_file = images_path / (label_file.stem + '.jpg')
        png_file = images_path / (label_file.stem + '.png')
        
        if not jpg_file.exists() and not png_file.exists():
            orphans.append(label_file.name)
    
    return orphans


def main():
    """Main function to fix all label files"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Fix YOLO label files')
    parser.add_argument('--dataset', type=str, default='dataset', 
                       help='Dataset root directory (default: dataset)')
    parser.add_argument('--num-classes', type=int, default=2,
                       help='Number of classes (default: 2)')
    parser.add_argument('--remap', action='store_true',
                       help='Remap invalid class IDs instead of removing them')
    parser.add_argument('--check-only', action='store_true',
                       help='Only check for issues, do not fix')
    parser.add_argument('--remove-orphans', action='store_true',
                       help='Remove orphan label files (no corresponding image)')
    
    args = parser.parse_args()
    
    dataset_root = Path(args.dataset)
    train_images = dataset_root / 'train' / 'images'
    train_labels = dataset_root / 'train' / 'labels'
    val_images = dataset_root / 'val' / 'images'
    val_labels = dataset_root / 'val' / 'labels'
    
    print(f"Fixing labels for {args.num_classes} classes")
    print(f"Dataset root: {dataset_root}")
    print("-" * 60)
    
    total_fixed = 0
    total_removed = 0
    total_errors = []
    
    # Process train labels
    if train_labels.exists():
        print(f"\nProcessing TRAIN labels...")
        label_files = list(train_labels.glob('*.txt'))
        print(f"Found {len(label_files)} label files")
        
        for label_file in label_files:
            if args.check_only:
                # Just validate without fixing
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                for line_num, line in enumerate(lines, 1):
                    parts = line.strip().split()
                    if len(parts) == 5:
                        try:
                            class_id = int(parts[0])
                            if class_id < 0 or class_id >= args.num_classes:
                                print(f"  {label_file.name}: Line {line_num} - Invalid class ID: {class_id}")
                        except ValueError:
                            pass
            else:
                fixed, removed, errors = fix_label_file(
                    label_file, 
                    num_classes=args.num_classes,
                    remove_invalid=not args.remap
                )
                total_fixed += fixed
                total_removed += removed
                total_errors.extend([f"{label_file.name}: {e}" for e in errors])
                
                if fixed > 0 or removed > 0:
                    print(f"  {label_file.name}: Fixed {fixed}, Removed {removed}")
    
    # Process val labels
    if val_labels.exists():
        print(f"\nProcessing VAL labels...")
        label_files = list(val_labels.glob('*.txt'))
        print(f"Found {len(label_files)} label files")
        
        for label_file in label_files:
            if args.check_only:
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                for line_num, line in enumerate(lines, 1):
                    parts = line.strip().split()
                    if len(parts) == 5:
                        try:
                            class_id = int(parts[0])
                            if class_id < 0 or class_id >= args.num_classes:
                                print(f"  {label_file.name}: Line {line_num} - Invalid class ID: {class_id}")
                        except ValueError:
                            pass
            else:
                fixed, removed, errors = fix_label_file(
                    label_file,
                    num_classes=args.num_classes,
                    remove_invalid=not args.remap
                )
                total_fixed += fixed
                total_removed += removed
                total_errors.extend([f"{label_file.name}: {e}" for e in errors])
                
                if fixed > 0 or removed > 0:
                    print(f"  {label_file.name}: Fixed {fixed}, Removed {removed}")
    
    # Check for missing labels
    print(f"\n{'='*60}")
    print("Checking for missing labels...")
    if train_images.exists() and train_labels.exists():
        missing = find_missing_labels(train_images, train_labels)
        if missing:
            print(f"  TRAIN: {len(missing)} images without labels")
            if len(missing) <= 10:
                for img in missing:
                    print(f"    - {img}")
        else:
            print("  TRAIN: All images have labels [OK]")
    
    if val_images.exists() and val_labels.exists():
        missing = find_missing_labels(val_images, val_labels)
        if missing:
            print(f"  VAL: {len(missing)} images without labels")
            if len(missing) <= 10:
                for img in missing:
                    print(f"    - {img}")
        else:
            print("  VAL: All images have labels [OK]")
    
    # Check for orphan labels
    print(f"\nChecking for orphan labels...")
    if train_images.exists() and train_labels.exists():
        orphans = find_orphan_labels(train_images, train_labels)
        if orphans:
            print(f"  TRAIN: {len(orphans)} orphan label files")
            if args.remove_orphans:
                for orphan in orphans:
                    (train_labels / orphan).unlink()
                    print(f"    Removed: {orphan}")
            elif len(orphans) <= 10:
                for orphan in orphans:
                    print(f"    - {orphan}")
        else:
            print("  TRAIN: No orphan labels [OK]")
    
    if val_images.exists() and val_labels.exists():
        orphans = find_orphan_labels(val_images, val_labels)
        if orphans:
            print(f"  VAL: {len(orphans)} orphan label files")
            if args.remove_orphans:
                for orphan in orphans:
                    (val_labels / orphan).unlink()
                    print(f"    Removed: {orphan}")
            elif len(orphans) <= 10:
                for orphan in orphans:
                    print(f"    - {orphan}")
        else:
            print("  VAL: No orphan labels [OK]")
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"  Total fixed: {total_fixed}")
    print(f"  Total removed: {total_removed}")
    if total_errors:
        print(f"  Errors: {len(total_errors)}")
        if len(total_errors) <= 10:
            for error in total_errors:
                print(f"    - {error}")
    print("Done!")


if __name__ == '__main__':
    main()
