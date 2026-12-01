from shoefoot import PRESETS, RunnerProfile, recommend


def texts(recs):
    return " ".join(r.text for r in recs)


def test_lateral_sport_with_running_shoe_warns():
    r = recommend(RunnerProfile(sport="lateral", shoe_type="running"))
    assert "боковыми" in texts(r)


def test_pain_triggers_alert():
    r = recommend(RunnerProfile(persistent_pain=True))
    assert any(x.level == "alert" for x in r)


def test_big_change_gives_transition_advice():
    r = recommend(RunnerProfile(), PRESETS["soft_cushioned"], PRESETS["minimal"])
    assert "переходного периода" in texts(r)


def test_every_recommendation_has_source_tag():
    r = recommend(RunnerProfile(shoe_km=800), PRESETS["baseline"], PRESETS["plate"])
    assert all(x.source for x in r)
    assert any("км" in x.text for x in r)
