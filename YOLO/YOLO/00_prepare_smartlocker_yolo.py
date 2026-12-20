"""Build a YOLO face-detection dataset from Smart Locker Asra/Ester photos.

Uses the existing YuNet ONNX model to propose one face box per image.
The largest detected face is assigned the identity class from its source folder.
Review previews in dataset_yolo/cek_visual before training; failed images are
listed in annotation_report.csv and are NOT silently given fabricated labels.
"""
from __future__ import annotations
import argparse
import csv
import math
import shutil
from pathlib import Path

import cv2

DEFAULT_SOURCE = Path(r"C:\Users\GAMING\smart-locker-faceid\dataset_raw")
DEFAULT_MODEL = Path(r"C:\Users\GAMING\smart-locker-faceid\face_detection_yunet.onnx")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
CLASSES = [("Asra", 0), ("Ester", 1)]


def make_detector(model: Path, score: float):
    if not model.is_file():
        raise SystemExit(f"Model YuNet tidak ditemukan: {model}")
    if hasattr(cv2, "FaceDetectorYN_create"):
        return cv2.FaceDetectorYN_create(str(model), "", (320, 320), score, 0.3, 5000)
    if hasattr(cv2, "FaceDetectorYN"):
        return cv2.FaceDetectorYN.create(str(model), "", (320, 320), score, 0.3, 5000)
    raise SystemExit(
        f"OpenCV {cv2.__version__} tidak menyediakan FaceDetectorYN. "
        "Coba: python -m pip install --upgrade opencv-python"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=Path("dataset_yolo"))
    ap.add_argument("--score", type=float, default=0.55)
    args = ap.parse_args()

    for folder, _ in CLASSES:
        p = args.source / folder
        if not p.is_dir():
            raise SystemExit(f"Folder sumber tidak ditemukan: {p}")
    if args.out.exists():
        raise SystemExit(
            f"Folder output sudah ada: {args.out}. Ubah nama/backup folder itu dahulu "
            "agar hasil lama tidak tertimpa."
        )

    detector = make_detector(args.model, args.score)
    images_dir = args.out / "images"
    labels_dir = args.out / "labels"
    preview_dir = args.out / "cek_visual"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir()
    preview_dir.mkdir()
    (args.out / "classes.txt").write_text("Asra\nEster\n", encoding="utf-8")

    report_rows = []
    totals = {"Asra": {"ok": 0, "failed": 0}, "Ester": {"ok": 0, "failed": 0}}
    for class_name, class_id in CLASSES:
        source_dir = args.source / class_name
        source_files = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        print(f"\n{class_name}: menemukan {len(source_files)} file gambar")
        for index, src in enumerate(source_files, 1):
            img = cv2.imread(str(src))
            if img is None:
                report_rows.append([class_name, src.name, "READ_ERROR", 0, "", ""])
                totals[class_name]["failed"] += 1
                continue
            h, w = img.shape[:2]
            detector.setInputSize((w, h))
            _, faces = detector.detect(img)
            if faces is None or len(faces) == 0:
                report_rows.append([class_name, src.name, "NO_FACE", 0, "", f"{w}x{h}"])
                totals[class_name]["failed"] += 1
                print(f"  [{index}/{len(source_files)}] NO_FACE: {src.name}")
                continue

            # One portrait is expected per file. Pick the largest detected face,
            # which generally excludes smaller background faces in this dataset.
            face = max(faces, key=lambda f: float(f[2]) * float(f[3]))
            x, y, bw, bh = map(float, face[:4])
            confidence = float(face[-1])
            x1 = max(0, int(math.floor(x)))
            y1 = max(0, int(math.floor(y)))
            x2 = min(w, int(math.ceil(x + bw)))
            y2 = min(h, int(math.ceil(y + bh)))
            if x2 <= x1 or y2 <= y1:
                report_rows.append([class_name, src.name, "INVALID_BOX", len(faces), confidence, f"{w}x{h}"])
                totals[class_name]["failed"] += 1
                continue

            stem = f"{class_name}__{src.stem}"
            out_image = images_dir / f"{stem}{src.suffix.lower()}"
            out_label = labels_dir / f"{stem}.txt"
            shutil.copy2(src, out_image)
            cx = ((x1 + x2) / 2) / w
            cy = ((y1 + y2) / 2) / h
            nw = (x2 - x1) / w
            nh = (y2 - y1) / h
            out_label.write_text(
                f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n",
                encoding="utf-8",
            )

            vis = img.copy()
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(vis, f"{class_name} {confidence:.2f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)
            cv2.imwrite(str(preview_dir / out_image.name), vis)
            report_rows.append([class_name, src.name, "OK", len(faces), f"{confidence:.4f}", f"{w}x{h}"])
            totals[class_name]["ok"] += 1
            if index % 10 == 0 or index == len(source_files):
                print(f"  [{index}/{len(source_files)}] selesai")

    report_path = args.out / "annotation_report.csv"
    with report_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "source_file", "status", "num_faces_detected", "selected_confidence", "image_size"])
        writer.writerows(report_rows)

    print("\n=== RINGKASAN ANOTASI YUNET ===")
    for name in ("Asra", "Ester"):
        print(f"{name}: berhasil={totals[name]['ok']}, perlu_diperiksa={totals[name]['failed']}")
    print(f"Total label YOLO: {sum(v['ok'] for v in totals.values())}")
    print(f"Preview kotak: {preview_dir.resolve()}")
    print(f"Laporan CSV : {report_path.resolve()}")
    print("PENTING: cek preview. Koreksi/hapus label yang kotaknya bukan wajah subjek sebelum split/training.")
    if sum(v["ok"] for v in totals.values()) == 0:
        raise SystemExit("Tidak ada wajah yang berhasil dideteksi; jangan lanjut training.")

if __name__ == "__main__":
    main()
