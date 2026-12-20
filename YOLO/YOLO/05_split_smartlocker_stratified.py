"""Stratified 70/20/10 split for single-class-per-image Asra/Ester YOLO data."""
from pathlib import Path
import random
import shutil
import yaml

SRC = Path("dataset_yolo")
DST = Path("dataset_v1")
RATIOS = (0.70, 0.20, 0.10)
SEED = 42

if not (SRC / "classes.txt").is_file():
    raise SystemExit("dataset_yolo/classes.txt tidak ditemukan. Jalankan skrip anotasi dahulu.")
if DST.exists():
    raise SystemExit(f"{DST} sudah ada. Backup/rename dahulu agar tidak tertimpa.")
classes = [x.strip() for x in (SRC / "classes.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
if len(classes) != 2:
    raise SystemExit(f"Diharapkan 2 kelas (Asra, Ester), ditemukan: {classes}")

by_class = {i: [] for i in range(len(classes))}
for img in sorted((SRC / "images").glob("*")):
    if img.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        continue
    label = SRC / "labels" / f"{img.stem}.txt"
    if not label.is_file():
        continue
    rows = [line.split() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 1 or len(rows[0]) != 5:
        print(f"SKIP label tidak sesuai satu wajah: {label.name}")
        continue
    cid = int(rows[0][0])
    if cid not in by_class:
        print(f"SKIP class_id tidak dikenal: {label.name}")
        continue
    by_class[cid].append(img)

rng = random.Random(SEED)
parts = {"train": [], "val": [], "test": []}
for cid, files in by_class.items():
    rng.shuffle(files)
    n = len(files)
    n_train = int(n * RATIOS[0])
    n_val = int(n * RATIOS[1])
    parts["train"].extend(files[:n_train])
    parts["val"].extend(files[n_train:n_train+n_val])
    parts["test"].extend(files[n_train+n_val:])

for split, files in parts.items():
    for sub in ("images", "labels"):
        (DST / sub / split).mkdir(parents=True, exist_ok=True)
    for img in files:
        shutil.copy2(img, DST / "images" / split / img.name)
        shutil.copy2(SRC / "labels" / f"{img.stem}.txt", DST / "labels" / split / f"{img.stem}.txt")

config = {
    "path": DST.resolve().as_posix(),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {i: name for i, name in enumerate(classes)},
}
(DST / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")

print("\n=== HASIL SPLIT STRATIFIED ===")
for split, files in parts.items():
    count = {name: 0 for name in classes}
    for img in files:
        row = (DST / "labels" / split / f"{img.stem}.txt").read_text().split()
        count[classes[int(row[0])]] += 1
    print(f"{split:5}: total={len(files)} | " + ", ".join(f"{k}={v}" for k, v in count.items()))
print(f"data.yaml: {(DST / 'data.yaml').resolve()}")
