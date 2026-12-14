"""Run all numbered figure scripts, or a selected figure group."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("all", "main", "supplementary"), default="all")
    args = parser.parse_args()
    with (ROOT / "figure_index.csv").open(encoding="utf-8", newline="") as handle:
        figures = list(csv.DictReader(handle))
    for figure in figures:
        group = "main" if figure["group"] == "mian" else "supplementary"
        if args.group != "all" and args.group != group:
            continue
        print(f"Figure {figure['figure']}: {figure['script']}", flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT / figure["script"])], cwd=ROOT, check=True)

if __name__ == "__main__":
    main()
