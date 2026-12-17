from __future__ import annotations
from PIL import Image, ImageDraw
from .model import Node
from .cushion import cushion_normal, lambert

PALETTE = {
    "": (120, 160, 220),
    ".mp4": (220, 120, 120),
    ".jpg": (220, 200, 120),
    ".txt": (160, 220, 160),
    "other": (180, 180, 180),
}


def render(node: Node, width: int = 1200, height: int = 800,
           use_cushion: bool = True) -> Image.Image:
    img = Image.new("RGB", (width, height), (20, 20, 24))
    draw = ImageDraw.Draw(img)

    for leaf in node.leaves():
        x, y, w, h = int(leaf.x), int(leaf.y), int(leaf.w), int(leaf.h)
        if w < 1 or h < 1:
            continue
        base = PALETTE.get(leaf.ext, PALETTE[""])
        if use_cushion and w >= 4 and h >= 4:
            # грубая заливка по центру + затемнение краёв
            draw.rectangle([x, y, x + w, y + h], fill=base)
            draw.rectangle([x, y, x + w, y + 1], fill=tuple(int(c * 0.6) for c in base))
            draw.rectangle([x, y + h - 1, x + w, y + h], fill=tuple(int(c * 0.6) for c in base))
            draw.rectangle([x, y, x + 1, y + h], fill=tuple(int(c * 0.7) for c in base))
            draw.rectangle([x + w - 1, y, x + w, y + h], fill=tuple(int(c * 0.7) for c in base))
        else:
            draw.rectangle([x, y, x + w, y + h], fill=base)
    return img
