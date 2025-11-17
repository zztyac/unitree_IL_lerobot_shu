#!/usr/bin/env python3
"""
Detect corrupted JSON files in Unitree JSON dataset
Read-only, outputs detailed error locations
"""

import json
import os
from pathlib import Path
from typing import List

def find_json_files(raw_dir: str) -> List[Path]:
    """Find all .json files in the directory"""
    path = Path(raw_dir)
    if not path.exists():
        print(f"Error: Directory does not exist: {raw_dir}")
        return []
    return sorted(path.rglob("*.json"))

def detect_json_errors(json_path: Path):
    """Try to load JSON and capture detailed errors"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            json.load(f)
        print(f"✓ OK: {json_path}")
        return True
    except json.JSONDecodeError as e:
        print(f"\n✗ JSON parsing failed: {json_path}")
        print(f"   Error type: {e.msg}")
        print(f"   Line: {e.lineno}  Column: {e.colno}  (Position: {e.pos})")
        
        # Try to show context around the error line
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            if 1 <= e.lineno <= len(lines):
                line = lines[e.lineno - 1]
                pointer = " " * (e.colno - 1) + "^"
                print(f"   Error line:\n     {line.rstrip()}")
                print(f"     {pointer}")
        except Exception:
            pass
        return False
    except Exception as e:
        print(f"\n! Other error: {json_path} -> {type(e).__name__}: {e}")
        return False

def main():
    # === Modify the raw_dir path here ===
    raw_dir = "/data/public/wrt/m2/a_zty/unitree/json_data/open_charge_door_1116"  # ← Modify here!
    # ====================================

    if not os.path.isdir(raw_dir):
        print(f"Please modify the raw_dir path! Current path is invalid: {raw_dir}")
        return

    json_files = find_json_files(raw_dir)
    if not json_files:
        print("No .json files found, please check the raw_dir path")
        return

    print(f"Detecting {len(json_files)} JSON files...\n")
    
    bad_count = 0
    for jp in json_files:
        if not detect_json_errors(jp):
            bad_count += 1

    print(f"\nDetection completed: {len(json_files) - bad_count} OK, {bad_count} corrupted")

if __name__ == "__main__":
    main()