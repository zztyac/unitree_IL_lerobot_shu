#!/usr/bin/env python
"""
Script: Rotate all color_2 images by 180 degrees
Function: Traverse all episode directories, find all *_color_2.jpg files and rotate them 180 degrees
"""

import os
from pathlib import Path
from PIL import Image
import tqdm

# Data directory
DATA_DIR = Path("/data/public/wrt/m2/a_zty/unitree/json_data/open_charge_door_1116")

def rotate_color2_images():
    """Rotate all color_2 images by 180 degrees"""
    
    # Get all episode directories
    episode_dirs = sorted([d for d in DATA_DIR.iterdir() if d.is_dir() and d.name.startswith("episode_")])
    
    print(f"Found {len(episode_dirs)} episode directories")
    print("=" * 70)
    
    total_files = 0
    processed_files = 0
    error_files = []
    
    # Iterate through each episode directory
    for episode_dir in tqdm.tqdm(episode_dirs, desc="Processing episodes"):
        colors_dir = episode_dir / "colors"
        
        if not colors_dir.exists():
            print(f"⚠️  Skipping {episode_dir.name}: colors directory does not exist")
            continue
        
        # Find all color_2 image files
        color2_files = sorted(colors_dir.glob("*_color_2.jpg"))
        
        if len(color2_files) == 0:
            continue
        
        total_files += len(color2_files)
        
        # Process each color_2 image
        for img_path in color2_files:
            try:
                # Read image
                img = Image.open(img_path)
                
                # Rotate 180 degrees
                rotated_img = img.rotate(180, expand=False)
                
                # Save back to original file
                rotated_img.save(img_path, quality=95)
                
                processed_files += 1
                
            except Exception as e:
                error_files.append((str(img_path), str(e)))
                print(f"\n✗ Failed to process {img_path.name}: {e}")
    
    # Print statistics
    print("\n" + "=" * 70)
    print("Processing completed!")
    print("=" * 70)
    print(f"Total files: {total_files}")
    print(f"Successfully processed: {processed_files}")
    print(f"Failed files: {len(error_files)}")
    
    if error_files:
        print("\nFailed files list:")
        for file_path, error in error_files:
            print(f"  - {file_path}: {error}")
    
    print("=" * 70)

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Rotate color_2 images by 180 degrees")
    print("=" * 70)
    print(f"Data directory: {DATA_DIR}")
    print()
    
    # Confirm operation
    response = input("Confirm to rotate all color_2 images? (yes/no): ")
    if response.lower() not in ['yes', 'y']:
        print("Operation cancelled")
        exit(0)
    
    print()
    rotate_color2_images()

