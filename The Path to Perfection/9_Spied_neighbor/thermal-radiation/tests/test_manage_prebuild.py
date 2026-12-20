from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_script_exists():
    assert (ROOT / "scripts/manage_prebuild.py").exists()


def test_script_has_commands():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import manage_prebuild as mp
    for fn in ["list_prebuilds", "create_prebuild",
               "delete_prebuild", "status"]:
        assert hasattr(mp, fn), f"Нет {fn}"
