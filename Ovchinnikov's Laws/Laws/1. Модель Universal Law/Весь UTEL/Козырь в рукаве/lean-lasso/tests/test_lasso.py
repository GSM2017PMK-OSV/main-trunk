from model.lasso import Lasso


def test_trajectory_starts_at_start():
    l = Lasso(0.25, 0.3, 5.0, 8.0)
    assert (l.position(0) == l.start).all()


def test_hit_when_target_near():
    l = Lasso(0.25, 0.3, 5.0, 8.0)
    target = l.position(0.1)
    assert l.hits(target, 0.1)
