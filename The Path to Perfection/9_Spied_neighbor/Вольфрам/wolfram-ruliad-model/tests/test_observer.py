from ruliad.observer import Observer


def test_can_compute():
    o = Observer(budget=100)
    assert o.can_compute(50)
    assert not o.can_compute(150)


def test_subjective_time():
    o = Observer()
    o.observe(42)
    o.observe(43)
    assert o.subjective_time == 2
    assert len(o.history) == 2


def test_effective_view_truncates():
    o = Observer(budget=1000)
    full = list(range(10_000))
    view = o.effective_view(full)
    assert len(view) < len(full)
