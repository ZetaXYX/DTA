from decimal import Decimal

from dta.evaluation import counts, micro_f1, wgo_counts, wgo_f1


def test_roboatom_inclusive_threshold_and_pooled_counts():
    exact = counts([(0, 7)], [(0, 10)], dataset="roboatom")
    missed = counts([(0, 6), (6, 10)], [(0, 10)], dataset="roboatom")
    assert exact == (1, 2)
    assert missed == (0, 3)
    assert micro_f1([exact, missed]) == 40


def test_wgo_requires_at_least_075():
    gold = [{"start_sec": 0, "end_sec": 20}]
    assert wgo_counts([0, 14, 20], gold) == (0, 3)
    assert wgo_counts([0, 15, 20], gold) == (1, 3)


def test_wgo_outer_alignment_preserves_denominator():
    edges = [0.0, 0.1, 0.2, 1.0, 2.0]
    gold = [{"start_sec": 0.2, "end_sec": 1.0}]
    assert wgo_counts(edges, gold) == (1, 5)
    assert edges == [0.0, 0.1, 0.2, 1.0, 2.0]


def test_wgo_rounds_each_source_before_averaging():
    sources = {"homer": [(1, 32)], "droid": [(1, 3)], "galaxea": [(1, 2)]}
    assert wgo_f1(sources) == Decimal("57.7")
