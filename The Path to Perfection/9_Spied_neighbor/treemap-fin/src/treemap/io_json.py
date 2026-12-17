"""
Экспорт/импорт раскладки и дерева в JSON.

Формат:
{
  "version": 1,
  "width": 1200,
  "height": 800,
  "tree": {
    "name": "root",
    "weight": 123,
    "ext": "dir",
    "x": 0, "y": 0, "w": 1200, "h": 800,
    "children": [ ... ]
  }
}
"""
from __future__ import annotations
import json
from typing import Optional
from .model import Node


def to_dict(node: Node) -> dict:
    return {
        "name": node.name,
        "weight": node.weight,
        "ext": node.ext,
        "depth": node.depth,
        "x": node.x, "y": node.y, "w": node.w, "h": node.h,
        "children": [to_dict(c) for c in node.children],
    }


def from_dict(d: dict) -> Node:
    n = Node(
        name=d.get("name", ""),
        weight=float(d.get("weight", 0.0)),
        ext=d.get("ext", ""),
        depth=int(d.get("depth", 0)),
    )
    n.x = float(d.get("x", 0.0))
    n.y = float(d.get("y", 0.0))
    n.w = float(d.get("w", 0.0))
    n.h = float(d.get("h", 0.0))
    n.children = [from_dict(c) for c in d.get("children", [])]
    return n


def save(node: Node, path: str, width: int = 1200, height: int = 800) -> None:
    payload = {
        "version": 1,
        "width": width,
        "height": height,
        "tree": to_dict(node),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load(path: str) -> tuple[Node, int, int]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("version") != 1:
        raise ValueError(f"unsupported version: {payload.get('version')}")
    tree = from_dict(payload["tree"])
    return tree, int(payload.get("width", 1200)), int(payload.get("height", 800))
