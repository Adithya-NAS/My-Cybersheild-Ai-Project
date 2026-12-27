import zipfile
import os

zip_path = r'C:\Users\Adithya N\my-app\data\raw\phase6_5_1_image\zenodo_phish_iris\archive\Phish-irish.zip'

with zipfile.ZipFile(zip_path, 'r') as zf:
    entries = zf.infolist()
    print(f"Total entries: {len(entries)}")

    total_uncompressed = 0
    image_count = 0
    dir_count = 0
    file_count = 0
    symlink_count = 0
    executable_count = 0
    nested_archive_count = 0
    unsafe_path_count = 0

    image_exts = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
    archive_exts = {'.zip', '.gz', '.tar', '.rar', '.7z'}
    exec_exts = {'.exe', '.bat', '.cmd', '.ps1', '.sh', '.py', '.pkl', '.pickle'}

    for info in entries:
        total_uncompressed += info.file_size
        name = info.filename

        # Check for directory
        if name.endswith('/'):
            dir_count += 1
            continue

        file_count += 1
        _, ext = os.path.splitext(name.lower())

        if ext in image_exts:
            image_count += 1
        if ext in archive_exts:
            nested_archive_count += 1
        if ext in exec_exts:
            executable_count += 1

        # Check for unsafe paths (path traversal)
        if name.startswith('..') or '..' in name.split('/') or name.startswith('/'):
            unsafe_path_count += 1

    print(f"Directories: {dir_count}")
    print(f"Files: {file_count}")
    print(f"Image files: {image_count}")
    print(f"Nested archives: {nested_archive_count}")
    print(f"Executables: {executable_count}")
    print(f"Unsafe paths: {unsafe_path_count}")
    print(f"Total uncompressed size: {total_uncompressed:,} bytes ({total_uncompressed / (1024*1024):.1f} MB)")

    # Print some sample entries
    print("\nSample entries:")
    for info in entries[:20]:
        print(f"  {info.filename} ({info.file_size:,} bytes)")
