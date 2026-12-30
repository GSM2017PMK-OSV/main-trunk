import json

from samadhi.__main__ import main


def test_cli_export(tmp_path):
    out = tmp_path / "hist.json"
    rc = main(["--steps", "50", "--export", str(out), "--noise", "0.0"])
    assert rc == 0
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data) == 50
