from samadhi.model import SamadhiModel
from samadhi.states import SamadhiLevel
from samadhi.trainer import train


def test_meditation_increases_concentration():
    model = SamadhiModel(n_objects=5, seed=1)
    start = model.consciousness.concentration()
    model.meditate(steps=100, focus=0, lr=0.1)
    assert model.consciousness.concentration() > start


def test_reaches_samadhi():
    model, report = train(steps=400, lr=0.1)
    assert report.reached
    assert report.final_level in (
        SamadhiLevel.SAVIKALPA,
        SamadhiLevel.NIRVIKALPA,
    )


def test_history_length():
    model = SamadhiModel()
    hist = model.meditate(steps=50)
    assert len(hist) == 50
