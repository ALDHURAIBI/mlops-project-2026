from compare import decide

GOOD = {"mcc": 0.9, "recall": 0.95, "false_positive_%": 0.1}
WORSE = {"mcc": 0.8, "recall": 0.9, "false_positive_%": 0.5}


def test_first_model_is_promoted():
    assert decide(GOOD, None, servable=True, has_champion=False) == (True, "no champion yet")


def test_better_or_equal_challenger_wins():
    assert decide(GOOD, WORSE, servable=True, has_champion=True)[0]
    assert decide(GOOD, GOOD, servable=True, has_champion=True)[0]


def test_worse_challenger_loses():
    assert not decide(WORSE, GOOD, servable=True, has_champion=True)[0]


def test_model_the_api_cannot_serve_is_never_promoted():
    assert not decide(GOOD, None, servable=False, has_champion=False)[0]


def test_champion_stays_when_not_comparable():
    promoted, reason = decide(GOOD, None, servable=True, has_champion=True)
    assert not promoted and "not comparable" in reason
