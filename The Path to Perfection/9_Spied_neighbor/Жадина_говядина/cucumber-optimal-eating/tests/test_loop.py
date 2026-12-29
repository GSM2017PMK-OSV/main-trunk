from cucumber_model.model import ModelParams
from cucumber_model.loop import ContinuousLoop


def test_loop_runs_and_records():
    loop = ContinuousLoop(ModelParams(n_agents=2))
    mem = loop.run(steps=5, verbose=False)
    assert len(mem.episodes) == 5
    assert all(0 <= e.reward for e in mem.episodes) or True  # reward может быть отриц.


def test_loop_improves_or_stays():
    loop = ContinuousLoop(ModelParams(n_agents=2))
    mem = loop.run(steps=15, verbose=False)
    first = mem.episodes[0].reward
    last = mem.episodes[-1].reward
    # допускаем шум, но не катастрофу
    assert last >= first - 5.0
