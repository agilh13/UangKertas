import random
import shutil
from pathlib import Path

import cv2
from sklearn.model_selection import train_test_split


IMG_SIZE = (224, 224)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def apply_histogram_equalization(image_bgr):
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    equalized = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    return equalized


def process_image(src_path, dst_path, use_he=False):
    image = cv2.imread(str(src_path))

    if image is None:
        print(f"Gagal membaca gambar: {src_path}")
        return

    image = cv2.resize(image, IMG_SIZE)

    if use_he:
        image = apply_histogram_equalization(image)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_path), image)


def prepare_dataset(input_dir, output_dir, use_he=False):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if output_dir.exists():
        shutil.rmtree(output_dir)

    class_dirs = sorted([folder for folder in input_dir.iterdir() if folder.is_dir()])

    for class_dir in class_dirs:
        class_name = class_dir.name

        image_paths = [
            file for file in class_dir.rglob("*")
            if file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if len(image_paths) < 3:
            print(f"Kelas {class_name} dilewati karena data terlalu sedikit.")
            continue

        train_files, temp_files = train_test_split(
            image_paths,
            train_size=0.7,
            random_state=42,
            shuffle=True
        )

        val_files, test_files = train_test_split(
            temp_files,
            train_size=0.5,
            random_state=42,
            shuffle=True
        )

        split_data = {
            "train": train_files,
            "val": val_files,
            "test": test_files
        }

        for split_name, files in split_data.items():
            for index, file in enumerate(files):
                new_filename = f"{class_name}_{index}{file.suffix.lower()}"
                dst_path = output_dir / split_name / class_name / new_filename
                process_image(file, dst_path, use_he=use_he)

        print(
            f"{class_name}: train={len(train_files)}, "
            f"val={len(val_files)}, test={len(test_files)}"
        )


if __name__ == "__main__":
    random.seed(42)

    print("Membuat dataset tanpa Histogram Equalization...")
    prepare_dataset(
        input_dir="data/raw",
        output_dir="data/processed_nohe",
        use_he=False
    )

    print("\nMembuat dataset dengan Histogram Equalization...")
    prepare_dataset(
        input_dir="data/raw",
        output_dir="data/processed_he",
        use_he=True
    )

    print("\nPreprocessing selesai.")
