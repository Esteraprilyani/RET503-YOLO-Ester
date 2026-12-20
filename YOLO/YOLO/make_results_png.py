"""Create shareable results.png plots from Ultralytics results.csv for E1 and E3."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ("E1_pretrained", "E3_tuning")


def read_rows(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = []
        for raw in reader:
            row = {(k or "").strip(): (v or "").strip() for k, v in raw.items()}
            rows.append(row)
        return rows


def numeric_series(rows, column):
    values = []
    for row in rows:
        try:
            values.append(float(row[column]))
        except (KeyError, ValueError, TypeError):
            values.append(float("nan"))
    return values


for exp in EXPERIMENTS:
    folder = ROOT / "hasil_praktik" / exp
    csv_path = folder / "results.csv"
    if not csv_path.is_file():
        raise SystemExit(f"Tidak ditemukan: {csv_path}")

    rows = read_rows(csv_path)
    if not rows:
        raise SystemExit(f"results.csv kosong: {csv_path}")

    columns = list(rows[0].keys())
    epochs = numeric_series(rows, "epoch") if "epoch" in columns else list(range(1, len(rows) + 1))
    # Prefer common Ultralytics metric columns; include only columns present.
    groups = [
        ("Training / validation loss", [c for c in columns if c.startswith("train/") or c.startswith("val/") and "loss" in c]),
        ("Detection metrics", [c for c in ("metrics/precision(B)", "metrics/recall(B)") if c in columns]),
        ("mAP", [c for c in ("metrics/mAP50(B)", "metrics/mAP50-95(B)") if c in columns]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    plotted_any = False
    for ax, (title, cols) in zip(axes, groups):
        if not cols:
            ax.text(0.5, 0.5, "Kolom metrik tidak ditemukan", ha="center", va="center")
            ax.set_title(title)
            ax.set_axis_off()
            continue
        for col in cols:
            vals = numeric_series(rows, col)
            ax.plot(epochs, vals, marker="o", linewidth=1.6, markersize=3, label=col)
            plotted_any = True
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")
    if not plotted_any:
        plt.close(fig)
        raise SystemExit(f"Tidak ada kolom metrik yang dikenali pada {csv_path}. Kolom: {columns}")

    fig.suptitle(f"{exp} — YOLO26n training results", fontsize=13)
    fig.tight_layout()
    out = folder / "results.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Created: {out}")

print("Selesai. results.png dibuat untuk E1_pretrained dan E3_tuning.")
