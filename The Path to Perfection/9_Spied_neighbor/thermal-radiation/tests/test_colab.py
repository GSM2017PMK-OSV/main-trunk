from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_colab_badge_script():
    assert (ROOT / "colab/badge.py").exists()


def test_colab_readme():
    assert (ROOT / "colab/README.md").exists()


def test_colab_url_format():
    import sys

    sys.path.insert(0, str(ROOT / "colab"))
    import badge

    url = badge.colab_url("notebooks/01_thermal_radiation.ipynb")
    assert url.startswith("https://colab.research.google.com/github/")
    assert url.endswith(".ipynb")


def test_colab_badge_markdown():
    import sys

    sys.path.insert(0, str(ROOT / "colab"))
    import badge

    md = badge.colab_badge("notebooks/01_thermal_radiation.ipynb")
    assert "Open In Colab" in md
    assert "colab-badge.svg" in md
