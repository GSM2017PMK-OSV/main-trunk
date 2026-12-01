from urm import URM, Source, Task


def make_task():
    return Task(
        states=["ok", "risk"],
        actions=["proceed", "wait"],
        prior=[0.5, 0.5],
        loss=[[0, 10], [2, 0]],
        needs=["facts"],
        deadline=10,
        budget=100,
        effort_limit=10,
        quality_min=0.8,
        risk_limit=0.2,
    )


def make_source():
    return Source(
        "doc", cost=1, time=1, effort=1, reliability=0.9, independence=1, error_risk=0.05, coverage=1, verifiability=0.8
    )


def test_prior_normalized():
    t = make_task()
    assert abs(t.prior.sum() - 1) < 1e-9


def test_update_preserves_probability():
    m = URM(make_task(), [make_source()])
    b = m.update("doc", [0.9, 0.1])
    assert abs(b.sum() - 1) < 1e-9
    assert (b >= 0).all()


def test_best_action():
    m = URM(make_task(), [make_source()])
    action, loss = m.best_action()
    assert action in ["proceed", "wait"]
    assert loss >= 0


def test_evi_nonnegative():
    m = URM(make_task(), [make_source()])
    assert m.evi("doc", [0.95, 0.05]) >= 0


def test_full_cost_positive_components():
    m = URM(make_task(), [make_source()])
    c = m.full_cost(make_source())
    assert c >= 0
