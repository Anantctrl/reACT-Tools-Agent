from react.models import ToolDecision
from react.runtime.loop_detector import LoopDetector


def test_no_loop_on_varying_calls():
    detector = LoopDetector(window=4, repeat_threshold=3)
    visited = []
    for i in range(4):
        d = ToolDecision(reason="r", name="search", arguments={"query": f"q{i}"})
        assert detector.record_and_check(visited, d) is False


def test_loop_detected_on_repeated_identical_calls():
    detector = LoopDetector(window=4, repeat_threshold=3)
    visited = []
    d = ToolDecision(reason="r", name="search", arguments={"query": "Tesla"})
    results = [detector.record_and_check(visited, d) for _ in range(3)]
    assert results == [False, False, True]


def test_window_limits_lookback():
    # threshold=3 but window=2 means we can never accumulate 3 in-window
    detector = LoopDetector(window=2, repeat_threshold=3)
    visited = []
    d = ToolDecision(reason="r", name="search", arguments={"query": "Tesla"})
    results = [detector.record_and_check(visited, d) for _ in range(5)]
    assert all(r is False for r in results)


def test_different_arguments_not_a_loop():
    detector = LoopDetector(window=4, repeat_threshold=3)
    visited = []
    d1 = ToolDecision(reason="r", name="search", arguments={"query": "Tesla"})
    d2 = ToolDecision(reason="r", name="search", arguments={"query": "Ford"})
    assert detector.record_and_check(visited, d1) is False
    assert detector.record_and_check(visited, d2) is False
    assert detector.record_and_check(visited, d1) is False  # only 2nd occurrence of d1
