import numpy as np
import pytest
from urm import URM, Source, Task

def make_task():
    return Task(
        states=["ok","risk"],
        actions=["proceed","wait"],
        prior=[.5,.5],
        loss=[[0,10],[2,0]],
        needs=["facts"],
        deadline=10,
        budget=100,
        effort_limit=10,
        quality_min=.8,
        risk_limit=.2,
    )

def make_source():
    return Source("doc",cost=1,time=1,effort=1,reliability=.9,
                  independence=1,error_risk=.05,coverage=1,verifiability=.8)

def test_prior_normalized():
    t=make_task()
    assert abs(t.prior.sum()-1)<1e-9

def test_update_preserves_probability():
    m=URM(make_task(),[make_source()])
    b=m.update("doc",[.9,.1])
    assert abs(b.sum()-1)<1e-9
    assert (b>=0).all()

def test_best_action():
    m=URM(make_task(),[make_source()])
    action,loss=m.best_action()
    assert action in ["proceed","wait"]
    assert loss>=0

def test_evi_nonnegative():
    m=URM(make_task(),[make_source()])
    assert m.evi("doc",[.95,.05])>=0

def test_full_cost_positive_components():
    m=URM(make_task(),[make_source()])
    c=m.full_cost(make_source())
    assert c>=0
