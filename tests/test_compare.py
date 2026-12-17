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


def with_days(newest, rest):
    return {"mcc": 0.5, "newest_day": {"day": "2018-02-15", "mcc": newest},
            "rest": {"mcc": rest}}


def test_with_feedback_the_newest_day_decides():
    champion = with_days(newest=0.2, rest=0.95)
    assert decide(with_days(0.8, 0.945), champion, True, True, tolerance=0.01)[0]
    assert not decide(with_days(0.1, 0.99), champion, True, True, tolerance=0.01)[0]


def test_switch_of_model_decided_by_the_team():
    """compare.switch_to: the challenger is promoted even with a lower
    test MCC, but never if the API cannot serve it."""
    promoted, reason = decide(WORSE, GOOD, servable=True, has_champion=True, switch=True)
    assert promoted and "switch" in reason
    assert not decide(WORSE, GOOD, servable=False, has_champion=True, switch=True)[0]


def test_forgetting_the_older_data_is_not_allowed():
    promoted, reason = decide(with_days(0.9, 0.80), with_days(0.2, 0.95), True, True, 0.01)
    assert not promoted and "older" in reason
