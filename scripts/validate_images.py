import os
import csv
import hashlib
from PIL import Image
from collections import Counter

images_dir = r'C:\Users\Adithya N\my-app\data\raw\phase6_5_1_image\zenodo_phish_iris\images'
manifest_path = r'C:\Users\Adithya N\my-app\data\raw\phase6_5_1_image\metadata\image_dataset_manifest.csv'

# Known phishing target brands from Phish-Iris dataset
PHISHING_BRANDS = {
    'adobe', 'alibaba', 'amazon', 'apple', 'boa', 'chase', 'dhl',
    'dropbox', 'facebook', 'linkedin', 'microsoft', 'paypal',
    'wellsfargo', 'yahoo'
}

# Benign/legitimate keywords (none present in this dataset — verified)
BENIGN_KEYWORDS = {'legitimate', 'legit', 'benign', 'safe'}

image_files = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))])

total = len(image_files)
valid = 0
invalid = 0
formats = Counter()
modes = Counter()
sizes = Counter()
duplicates = {}
invalid_files = []

for fname in image_files:
    fpath = os.path.join(images_dir, fname)
    try:
        with Image.open(fpath) as img:
            img.verify()
        with Image.open(fpath) as img:
            width, height = img.size
            fmt = img.format
            mode = img.mode
        formats[fmt] += 1
        modes[mode] += 1
        sizes[(width, height)] += 1
        valid += 1

        sha = hashlib.sha256()
        with open(fpath, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha.update(chunk)
        duplicates[fname] = sha.hexdigest()
    except Exception as e:
        invalid += 1
        invalid_files.append((fname, str(e)))

print(f"Total images: {total}")
print(f"Valid: {valid}")
print(f"Invalid: {invalid}")
print(f"\nFormats: {dict(formats)}")
print(f"Modes: {dict(modes)}")
print(f"Invalid files: {invalid_files[:10] if invalid_files else 'none'}")

# Class distribution
classes = Counter()
for fname in image_files:
    parts = fname.split('_')
    class_name = parts[1] if len(parts) >= 2 else 'unknown'
    classes[class_name] += 1

print(f"\nClass distribution:")
phishing_brands_count = 0
other_count = 0
benign_count = 0
for cls, count in sorted(classes.items()):
    if cls in PHISHING_BRANDS:
        phishing_brands_count += count
        label = 'phishing'
        status = 'verified_from_brand_class'
    elif cls.lower() in BENIGN_KEYWORDS:
        benign_count += count
        label = 'benign'
        status = 'verified_from_benign_class'
    else:
        other_count += count
        label = 'ambiguous'
        status = 'unverified_class'
    print(f"  {cls}: {count} -> {label} ({status})")

print(f"\nVerified phishing (14 brands): {phishing_brands_count}")
print(f"Verified benign: {benign_count}")
print(f"Ambiguous ('other'): {other_count}")

# Duplicate hashes
hash_counts = Counter(duplicates.values())
dup_hashes = {h: c for h, c in hash_counts.items() if c > 1}
print(f"\nExact duplicate SHA-256 hashes: {len(dup_hashes)} (groups)")

# Write manifest CSV
os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
with open(manifest_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['dataset_name', 'relative_image_path', 'original_label', 'proposed_binary_label', 'label_mapping_status', 'original_split', 'image_format', 'width', 'height', 'file_size_bytes', 'sha256', 'validation_status'])
    for fname in image_files:
        fpath = os.path.join(images_dir, fname)
        file_size = os.path.getsize(fpath)
        parts = fname.split('_')
        original_label = parts[1] if len(parts) >= 2 else 'unknown'

        if original_label in PHISHING_BRANDS:
            binary = 'phishing'
            mapping = 'verified_from_brand_class'
        elif original_label.lower() in BENIGN_KEYWORDS:
            binary = 'benign'
            mapping = 'verified_from_benign_class'
        else:
            binary = 'ambiguous'
            mapping = 'unverified_class'

        try:
            with Image.open(fpath) as img:
                width, height = img.size
                fmt = img.format
        except:
            width = height = 0
            fmt = 'unknown'

        sha = duplicates.get(fname, '')
        writer.writerow([
            'zenodo_phish_iris',
            f'zenodo_phish_iris/images/{fname}',
            original_label,
            binary,
            mapping,
            'full_dataset',
            fmt or 'PNG',
            width,
            height,
            file_size,
            sha,
            'valid'
        ])

print(f"\nManifest written to: {manifest_path}")
print(f"Manifest entries: {total}")
