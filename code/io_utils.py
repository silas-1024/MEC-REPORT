"""
Utilities for writing CSV, summary text, and numerical results.

All output paths are resolved relative to a *results* directory.
"""

import csv
from pathlib import Path
from typing import Any


def ensure_dirs(out_dir: Path) -> tuple[Path, Path, Path]:
    """Create and return (out_dir, figures_dir, csv_dir)."""
    out_dir = Path(out_dir).resolve()
    fig_dir = out_dir / "figures"
    csv_dir = out_dir / "csv"
    fig_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)
    return out_dir, fig_dir, csv_dir


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    """Write a list of dicts to a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_text(path: Path, text: str):
    """Write a plain-text file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
