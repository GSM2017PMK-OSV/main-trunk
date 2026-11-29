from shoefoot.cli import main


def test_demo_creates_outputs(tmp_path):
    main(["demo", "--out", str(tmp_path)])
    for f in ("force_curves.png", "sweep_ks.png", "foot_torque_share.png", "metrics.csv"):
        assert (tmp_path / f).stat().st_size > 0
