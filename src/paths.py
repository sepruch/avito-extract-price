"""Каталоги относительно корня проекта. Не зависят от текущей папки терминала."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
WEIGHTS = ROOT / "weights"
