from river_house.config import default_config
from river_house.io_yaml import (
    config_to_dict, config_from_dict, save_config, load_config
)


def test_roundtrip_dict():
    cfg = default_config()
    d = config_to_dict(cfg)
    cfg2 = config_from_dict(d)
    assert set(cfg2.agents) == set(cfg.agents)
    assert cfg2.alpha == cfg.alpha
    assert cfg2.beta == cfg.beta


def test_roundtrip_file(tmp_path):
    cfg = default_config()
    p = tmp_path / "cfg.yaml"
    save_config(cfg, p)
    cfg2 = load_config(p)
    assert cfg2.agents["som"].K == cfg.agents["som"].K
    assert cfg2.seed == cfg.seed
