"""Тесты для Nail Puller, AI Mother, Patch Pilot, Dashboard, Telegram."""

import json
from pathlib import Path

import pytest

from scripts.nail_puller import classify_file
from scripts.ai_mother import generate_toy, generate_report
from scripts.patch_pilot import repair_file
from scripts.dashboard import render_dashboard
from scripts.telegram_notify import build_message


def test_classify_backup(tmp_path: Path):
    f = tmp_path / "test.py.backup"
    f.write_text("printtttt('hello')")
    nails = classify_file(f)
    assert any(n["category"] == "orphan_file" for n in nails)


def test_classify_thumbs(tmp_path: Path):
    f = tmp_path / "Thumbs.db"
    f.write_bytes(b"\x00\x01")
    nails = classify_file(f)
    assert any(n["category"] == "orphan_file" for n in nails)


def test_generate_toy():
    jewelry = [
        {"name": "a.py", "size": 100, "melted_at": "2026-01-01", "energy_yield": 1, "category": "syntax_error"},
        {"name": "b.py.backup", "size": 50, "melted_at": "2026-01-01", "energy_yield": 1, "category": "orphan_file"},
    ]
    toy = generate_toy(jewelry, [])
    assert toy["relic_count"] == 2
    assert len(toy["toys"]) == 2
    assert all("weight" in t and "color" in t and "hint" in t for t in toy["toys"])
    assert "message_to_son" in toy


def test_generate_report():
    jewelry = [
        {"name": "a.py", "size": 100, "melted_at": "2026-01-01", "energy_yield": 1}
    ]
    report = generate_report(jewelry, [])
    assert "Украшения от мамы" in report
    assert "a.py" in report


def test_repair_orphan(tmp_path: Path):
    f = tmp_path / "Thumbs.db"
    f.write_bytes(b"\x00\x01")
    result = repair_file(f, "orphan_file")
    assert result["status"] == "deleted"
    assert not f.exists()


def test_repair_syntax_skip(tmp_path: Path):
    f = tmp_path / "broken.yaml"
    f.write_text("key: [unclosed")
    result = repair_file(f, "syntax_error")
    assert result["status"] in ("skipped", "unrepairable", "error")


def test_dashboard_render():
    jewelry = [{"name": "a.py", "size": 100, "energy_yield": 1, "category": "syntax_error"}]
    toy = {"relic_count": 1, "toys": [{"id": "a.py", "weight": 1, "color": "#fff", "hint": "test"}]}
    repaired = [{"original_file": "a.py", "status": "deleted", "message": "ok"}]
    nails = [{"file": "a.py", "category": "syntax_error", "description": "test"}]
    html = render_dashboard(jewelry, toy, repaired, nails)
    assert "<!DOCTYPE html>" in html
    assert "Nail Puller Dashboard" in html
    assert "a.py" in html


def test_telegram_message():
    jewelry = [{"name": "a.py", "energy_yield": 3}]
    toy = {"message_to_son": "Hello"}
    repaired = []
    nails = []
    msg = build_message(jewelry, toy, repaired, nails)
    assert "Nail Puller" in msg
    assert "3" in msg
    assert "Hello" in msg
