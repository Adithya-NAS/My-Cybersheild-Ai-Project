import zipfile
import os

zip_path = r'C:\Users\Adithya N\my-app\data\raw\phase6_5_1_image\zenodo_phish_iris\archive\Phish-irish.zip'

with zipfile.ZipFile(zip_path, 'r') as zf:
    entries = zf.infolist()

    # Get all unique directory names (classes)
    dirs = set()
    for info in entries:
        name = info.filename
        if name.endswith('/'):
            # Directory entry like Phish-irish/adobe/
            parts = name.strip('/').split('/')
            if len(parts) == 2:  # Phish-irish/<class>/
                dirs.add(parts[1])

    print(f"Distinct class directories: {len(dirs)}")
    for d in sorted(dirs):
        print(f"  {d}")

    # Also check for 'other' class contents - sample some filenames
    print("\n--- Sample 'other' filenames ---")
    other_count = 0
    for info in entries:
        name = info.filename
        if name.endswith('/') or 'other' not in name.lower():
            continue
        if other_count < 10:
            print(f"  {name}")
        other_count += 1
    print(f"Total files with 'other' in name: {other_count}")
