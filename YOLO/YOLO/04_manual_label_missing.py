"""Manual YOLO annotation for the one Asra photo missed by YuNet.

Run from the YOLO project working directory:
    python 04_manual_label_missing.py

Drag a rectangle around the complete face region (including the mask), then
press ENTER or SPACE to accept. Press ESC to cancel.
"""
from __future__ import annotations
import csv
import shutil
from pathlib import Path

import cv2

SOURCE_IMAGE = Path(
    r"C:\Users\GAMING\smart-locker-faceid\dataset_raw\Asra\Asra_20261001_sesi1_terang_034.png"
)
OUT = Path("dataset_yolo")
CLASS_NAME = "Asra"
CLASS_ID = 0


def main() -> None:
    if not SOURCE_IMAGE.is_file():
        raise SystemExit(f"Foto sumber tidak ditemukan: {SOURCE_IMAGE}")
    classes_file = OUT / "classes.txt"
    if not classes_file.is_file():
        raise SystemExit("dataset_yolo/classes.txt tidak ditemukan. Jalankan persiapan anotasi dahulu.")
    classes = [x.strip() for x in classes_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(classes) <= CLASS_ID or classes[CLASS_ID] != CLASS_NAME:
        raise SystemExit(f"Urutan kelas tidak sesuai. Isi classes.txt saat ini: {classes}")

    image = cv2.imread(str(SOURCE_IMAGE))
    if image is None:
        raise SystemExit(f"OpenCV tidak dapat membaca gambar: {SOURCE_IMAGE}")
    h, w = image.shape[:2]
    print("Buat kotak mengelilingi area wajah Asra, termasuk masker.")
    print("Klik-tahan dan tarik mouse; tekan ENTER/SPACE untuk simpan, ESC untuk batal.")
    roi = cv2.selectROI("Manual bounding box - Asra 034", image, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    x, y, bw, bh = map(int, roi)
    if bw <= 0 or bh <= 0:
        raise SystemExit("Anotasi dibatalkan atau kotak kosong; belum ada file yang disimpan.")

    # Clamp ROI to image bounds and convert to normalized YOLO xywh.
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w, x + bw), min(h, y + bh)
    if x2 <= x1 or y2 <= y1:
        raise SystemExit("Kotak tidak valid; ulangi anotasi.")
    cx = ((x1 + x2) / 2) / w
    cy = ((y1 + y2) / 2) / h
    nw = (x2 - x1) / w
    nh = (y2 - y1) / h

    images_dir = OUT / "images"
    labels_dir = OUT / "labels"
    preview_dir = OUT / "cek_visual"
    for folder in (images_dir, labels_dir, preview_dir):
        folder.mkdir(parents=True, exist_ok=True)

    stem = f"{CLASS_NAME}__{SOURCE_IMAGE.stem}"
    out_image = images_dir / f"{stem}{SOURCE_IMAGE.suffix.lower()}"
    out_label = labels_dir / f"{stem}.txt"
    preview = preview_dir / f"{stem}{SOURCE_IMAGE.suffix.lower()}"
    if out_image.exists() or out_label.exists():
        raise SystemExit(f"File output sudah ada: {stem}. Tidak ditimpa.")

    shutil.copy2(SOURCE_IMAGE, out_image)
    out_label.write_text(f"{CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n", encoding="utf-8")
    vis = image.copy()
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
    cv2.putText(vis, "Asra MANUAL", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)
    cv2.imwrite(str(preview), vis)

    report = OUT / "annotation_report.csv"
    headers = ["class", "source_file", "status", "num_faces_detected", "selected_confidence", "image_size"]
    rows = []
    if report.exists():
        with report.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = [r for r in reader if r.get("source_file") != SOURCE_IMAGE.name]
    rows.append({
        "class": CLASS_NAME,
        "source_file": SOURCE_IMAGE.name,
        "status": "MANUAL_OK",
        "num_faces_detected": "1 (manual)",
        "selected_confidence": "manual",
        "image_size": f"{w}x{h}",
    })
    with report.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    print("\nAnotasi manual berhasil disimpan.")
    print(f"Gambar : {out_image}")
    print(f"Label  : {out_label}")
    print(f"Preview: {preview}")
    print("Buka folder dataset_yolo/cek_visual dan periksa kotak hijau sebelum lanjut.")


if __name__ == "__main__":
    main()
