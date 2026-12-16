from swarm.verify import verify_patch, two_way_verify


def test_verify_patch_ok():
    fn = lambda x: (x * 100) // 2500
    r = verify_patch(fn, range(0, 10000, 100), lambda x: (x * 100) // 2500)
    assert r.ok
    assert r.passed == r.total


def test_verify_patch_fail():
    fn = lambda x: x // 2500          # забыли *100
    r = verify_patch(fn, range(0, 10000, 100), lambda x: (x * 100) // 2500)
    assert not r.ok
    assert r.passed < r.total
    assert len(r.failures) > 0


def test_verify_patch_exception():
    fn = lambda x: 1 // 0
    r = verify_patch(fn, [1, 2, 3], lambda x: 1)
    assert not r.ok
    assert r.passed == 0


def test_two_way_verify():
    fn = lambda x: (x * 100) // 2500
    r = two_way_verify(fn, lambda x: (x * 100) // 2500, lo=0, hi=10000, step=100)
    assert r.ok
    assert r.total == 200  # 100 forward + 100 reverse
