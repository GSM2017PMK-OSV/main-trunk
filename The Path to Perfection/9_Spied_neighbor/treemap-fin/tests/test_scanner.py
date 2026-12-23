import os

from treemap.scanner import scan_path


def test_scan_simple(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    (tmp_path / "b.mp4").write_bytes(b"x" * 1000)
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.jpg").write_bytes(b"y" * 500)

    root = scan_path(str(tmp_path), max_depth=5)
    assert root.total_weight() >= 1505
    names = {l.name for l in root.leaves()}
    assert "a.txt" in names
    assert "b.mp4" in names
    assert "c.jpg" in names


def test_scan_depth_limit(tmp_path):
    p = tmp_path
    for i in range(10):
        p = p / f"d{i}"
        p.mkdir()
    (p / "deep.txt").write_text("x")
    root = scan_path(str(tmp_path), max_depth=3)
    assert root.depth == 0
    # глубокий файл не должен появиться
    names = {l.name for l in root.leaves()}
    assert "deep.txt" not in names


def test_scan_noaccess(tmp_path):
    # создаём файл и убираем права (только для POSIX)
    if os.name == "nt":
        return
    f = tmp_path / "secret.txt"
    f.write_text("x")
    os.chmod(f, 0o000)
    try:
        root = scan_path(str(tmp_path), max_depth=5)
        assert root is not None
    finally:
        os.chmod(f, 0o644)
