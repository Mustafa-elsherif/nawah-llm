from nawah.memorization import CopyDetector


def test_copied_runs_are_found():
    detector = CopyDetector(range(100), span=4)
    assert detector.copied_share([200, 10, 11, 12, 13, 201, 202, 203]) == 0.5


def test_short_overlaps_do_not_count():
    detector = CopyDetector(range(100), span=4)
    assert detector.copied_share([10, 11, 12, 50, 51, 52]) == 0.0
    assert detector.copied_share([]) == 0.0
