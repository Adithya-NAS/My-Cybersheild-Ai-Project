import zipfile
import os
import shutil

zip_path = r'C:\Users\Adithya N\my-app\data\raw\phase6_5_1_image\zenodo_phish_iris\archive\Phish-irish.zip'
extract_dir = r'C:\Users\Adithya N\my-app\data\raw\phase6_5_1_image\zenodo_phish_iris\images'

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}

with zipfile.ZipFile(zip_path, 'r') as zf:
    entries = zf.infolist()
    extracted = 0
    skipped = 0
    for info in entries:
        name = info.filename
        if name.endswith('/'):
            continue  # skip directories

        # Path traversal protection
        parts = name.split('/')
        if name.startswith('..') or '..' in parts or name.startswith('/'):
            skipped += 1
            continue

        _, ext = os.path.splitext(name.lower())
        if ext not in IMAGE_EXTS:
            skipped += 1
            continue

        # Extract to flat images directory (preserve class in filename)
        # Use the relative path components as part of filename to avoid collisions
        base_name = '_'.join(parts)  # e.g., Phish-irish_adobe_adobe (1).png
        dest_path = os.path.join(extract_dir, base_name)

        zf.extract(info, extract_dir, pwd=None)
        # Rename from nested path to flat name
        actual_path = os.path.join(extract_dir, name)
        if os.path.exists(actual_path) and actual_path != dest_path:
            shutil.move(actual_path, dest_path)
            # Clean up empty parent dirs
        extracted += 1

    # Remove empty nested directories
    for root, dirs, files in os.walk(extract_dir, topdown=False):
        for d in dirs:
            p = os.path.join(root, d)
            if not os.listdir(p):
                os.rmdir(p)

    print(f"Extracted: {extracted} images")
    print(f"Skipped: {skipped} non-image entries")
    print(f"Images directory: {extract_dir}")
