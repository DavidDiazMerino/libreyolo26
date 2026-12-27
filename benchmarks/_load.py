"""Load a packaged LibreYOLO26 checkpoint state dict through ly26.core."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = os.environ.get("LY26_SRC", str(ROOT / "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)


def load(arch: dict, sd: dict):
    """Strict load through the reference model code from a packaged state dict."""
    from ly26 import core

    real_load = core.torch.load
    core.torch.load = lambda *a, **k: {**arch, "model": sd}
    try:
        return core.load_model_from_checkpoint(__file__, device="cpu", use_ema=False)[0]
    finally:
        core.torch.load = real_load
