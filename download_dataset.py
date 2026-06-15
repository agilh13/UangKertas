import kagglehub
import shutil
from pathlib import Path

print("Mulai download dataset dari Kaggle...")

path = kagglehub.dataset_download("fannyzahrahramadhan/uang-emisi-2022-baru")

dataset_path = Path(path)
print("Path dataset dari Kaggle:")
print(dataset_path)

source_candidates = list(dataset_path.rglob("Uang Baru"))

if not source_candidates:
    raise FileNotFoundError("Folder 'Uang Baru' tidak ditemukan. Cek hasil download dataset.")

source_dir = source_candidates[0]
target_dir = Path("data/raw")
target_dir.mkdir(parents=True, exist_ok=True)

folder_mapping = {
    "1k": "1000",
    "2k": "2000",
    "5k": "5000",
    "10k": "10000",
    "20k": "20000",
    "50k": "50000",
    "100rb": "100000"
}

def normalize_folder_name(name):
    return name.lower().replace(" ", "")

print("\nFolder sumber ditemukan:")
print(source_dir)

print("\nMemindahkan dan merapikan folder dataset ke data/raw...")

for folder in source_dir.iterdir():
    if folder.is_dir():
        normalized_name = normalize_folder_name(folder.name)
        new_folder_name = folder_mapping.get(normalized_name, folder.name)

        destination = target_dir / new_folder_name

        if destination.exists():
            shutil.rmtree(destination)

        shutil.copytree(folder, destination)

print("\nDataset berhasil dimasukkan ke data/raw.")
print("Struktur dataset akhir:")

image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

for folder in sorted(target_dir.iterdir()):
    if folder.is_dir():
        total_images = len([
            file for file in folder.rglob("*")
            if file.suffix.lower() in image_extensions
        ])
        print(f"{folder.name}: {total_images} gambar")
