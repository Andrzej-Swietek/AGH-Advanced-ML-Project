"""Answer scoring. Every metric takes the best match over all accepted answers."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

STOP_WORDS = frozenset({"the", "a", "an", "of", "and", "w", "we", "z", "ze", "na", "do", "od", "u", "i",
                        "pan", "pani", "panna", "pana"})
LEADING_ARTICLE = re.compile(r"^(the|a|an) ")
PUNCTUATION = re.compile(r"[^\w\s]")
MIN_CONTAINED_LENGTH = 3
METRICS = ("exact", "contains", "lenient", "f1")


@dataclass(frozen=True, slots=True)
class Scores:
    exact: bool
    contains: bool
    lenient: bool
    f1: float


@dataclass(frozen=True, slots=True)
class MetricSummary:
    count: int
    exact: float
    contains: float
    lenient: float
    f1: float


def normalise(text: str) -> str:
    """Lower case, no punctuation, single spaces, no leading English article."""
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    text = re.sub(r"\s+", " ", PUNCTUATION.sub(" ", text)).strip()
    return LEADING_ARTICLE.sub("", text)


def strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.replace("ł", "l").replace("Ł", "L"))
    return "".join(character for character in decomposed if not unicodedata.combining(character))


def stem(token: str) -> str:
    """Crude stem that tolerates Polish inflection endings of up to three letters."""
    return token if len(token) <= 4 else token[:max(4, len(token) - 3)]


def content_tokens(text: str) -> list[str]:
    return [token for token in strip_diacritics(normalise(text)).split() if token not in STOP_WORDS]


def exact_match(prediction: str, gold: str) -> bool:
    return normalise(prediction) == normalise(gold)


def contains_match(prediction: str, gold: str) -> bool:
    """The previous group's metric: either normalised string contains the other."""
    predicted, expected = normalise(prediction), normalise(gold)
    return len(predicted) >= MIN_CONTAINED_LENGTH and (expected in predicted or predicted in expected)


def lenient_match(prediction: str, gold: str) -> bool:
    """Every content word of the gold answer appears in the prediction, inflected forms included."""
    expected, predicted = content_tokens(gold), content_tokens(prediction)
    return bool(expected) and all(any(candidate.startswith(stem(token)) for candidate in predicted) for token in expected)


def token_f1(prediction: str, gold: str) -> float:
    """SQuAD-style token F1 on stems."""
    predicted = [stem(token) for token in content_tokens(prediction)]
    expected = [stem(token) for token in content_tokens(gold)]
    common = sum(min(predicted.count(token), expected.count(token)) for token in set(predicted))
    if common == 0:
        return 0.0
    precision, recall = common / len(predicted), common / len(expected)
    return 2 * precision * recall / (precision + recall)


def score_answer(prediction: str, golds: Sequence[str]) -> Scores:
    return Scores(
        exact=any(exact_match(prediction, gold) for gold in golds),
        contains=any(contains_match(prediction, gold) for gold in golds),
        lenient=any(lenient_match(prediction, gold) for gold in golds),
        f1=max(token_f1(prediction, gold) for gold in golds),
    )


def summarise(scores: Iterable[Scores]) -> MetricSummary:
    collected = list(scores)
    count = max(len(collected), 1)
    return MetricSummary(
        count=len(collected),
        exact=sum(score.exact for score in collected) / count,
        contains=sum(score.contains for score in collected) / count,
        lenient=sum(score.lenient for score in collected) / count,
        f1=sum(score.f1 for score in collected) / count,
    )
