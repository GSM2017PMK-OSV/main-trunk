from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_discord_script_exists():
    assert (ROOT / "scripts/notify_discord.py").exists()


def test_discord_functions():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import notify_discord as nd

    assert hasattr(nd, "send")
    assert hasattr(nd, "send_embed")
