"""書体の名前。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path


@lru_cache(256)
def name_of(file: str, index: int = 0) -> str:
    from PIL import ImageFont
    try:
        return " ".join(q for q in ImageFont.truetype(file, 16, index=index).getname() if q)
    except (OSError, ValueError):
        return Path(file).stem
