import pytest

from ragvsft.scoring import contains_match, exact_match, lenient_match, score_answer, summarise, token_f1


@pytest.mark.parametrize(("prediction", "gold"), [
    ("Izabelinem", "Izabelin"),
    ("Rzeckiego", "Ignacy Rzecki"[7:]),
    ("Stawskiej", "pani Stawska"),
    ("Hreczechą", "Hreczecha"),
    ("Pan Ignacy Rzecki", "Ignacy Rzecki"),
])
def test_lenient_match_accepts_polish_inflection(prediction: str, gold: str) -> None:
    assert lenient_match(prediction, gold)


@pytest.mark.parametrize(("prediction", "gold"), [
    ("Shadowfax", "Strider"),
    ("Wokulski", "Ignacy Rzecki"),
    ("dwanaście rubli", "dwanaście rubli pięćdziesiąt kopiejek"),
    ("", "Frodo"),
])
def test_lenient_match_rejects_wrong_or_partial_answers(prediction: str, gold: str) -> None:
    assert not lenient_match(prediction, gold)


def test_exact_match_ignores_case_punctuation_and_leading_article() -> None:
    assert exact_match("The Balrog.", "A Balrog")
    assert not exact_match("Balrogs", "A Balrog")


def test_contains_match_reproduces_previous_metric() -> None:
    assert contains_match("Frodo", "Frodo Baggins")
    assert contains_match("Frodo Baggins of the Shire", "Frodo Baggins")
    assert not contains_match("Fr", "Frodo Baggins")


def test_token_f1_counts_partial_overlap() -> None:
    assert token_f1("dwanaście rubli", "dwanaście rubli pięćdziesiąt kopiejek") == pytest.approx(2 / 3)
    assert token_f1("Gandalf", "Saruman") == 0.0


def test_score_answer_takes_best_alias() -> None:
    scores = score_answer("Imladris", ("Rivendell", "Imladris"))
    assert scores.exact and scores.lenient and scores.f1 == 1.0


def test_summarise_averages_metrics() -> None:
    summary = summarise([score_answer("Gimli", ("Gimli",)), score_answer("Legolas", ("Gimli",))])
    assert summary.count == 2
    assert summary.exact == 0.5
