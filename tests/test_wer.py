import pytest

from local_speak.wer import Score, normalize, score


def test_normalize_ignores_case_and_punctuation():
    assert normalize("Hello, World!  It's  “fine”.") == ["hello", "world", "it's", "fine"]
    assert normalize("¿Qué tal, mañana?") == ["qué", "tal", "mañana"]
    assert normalize("'quoted' don’t") == ["quoted", "don't"]


def test_perfect_match():
    s = score("Send it tomorrow.", "send it tomorrow")
    assert (s.words, s.errors, s.wer) == (3, 0, 0.0)


def test_error_kinds():
    s = score("the cat sat on the mat", "the bat sat on mat today")
    assert s.words == 6
    assert (s.substitutions, s.deletions, s.insertions) == (1, 1, 1)
    assert s.wer == pytest.approx(3 / 6)


def test_empty_hypothesis_is_all_deletions():
    s = score("one two three", "")
    assert (s.deletions, s.wer) == (3, 1.0)


def test_scores_add_up():
    total = score("a b", "a c") + score("c d e", "c d e")
    assert total == Score(words=5, substitutions=1)
    assert total.wer == pytest.approx(0.2)
