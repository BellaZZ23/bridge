"""
Compare this repository's mean Tb.Th with BoneJ's.

    python validation/bonej_comparison/compare.py

Reads expected.csv (written by export_masks.py) and bonej.csv, which you fill
in from BoneJ with two columns:  name,bonej_tbth_mean_um
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ours = {r["name"]: r for r in csv.DictReader((HERE / "expected.csv").open())}
    theirs = {r["name"]: float(r["bonej_tbth_mean_um"])
              for r in csv.DictReader((HERE / "bonej.csv").open()) if r.get("bonej_tbth_mean_um")}
    print(f"{'mask':32s} {'nominal':>8s} {'ours':>8s} {'BoneJ':>8s} {'diff':>7s}")
    diffs = []
    for name, r in ours.items():
        if name not in theirs:
            continue
        o, b = float(r["ours_tbth_mean_um"]), theirs[name]
        d = 100.0 * (o - b) / b
        diffs.append(abs(d))
        print(f"{name:32s} {r['nominal_um'] or '-':>8} {o:8.1f} {b:8.1f} {d:+6.1f}%")
    if diffs:
        print(f"\nLargest difference {max(diffs):.1f}%, mean {sum(diffs) / len(diffs):.1f}%")


if __name__ == "__main__":
    main()
