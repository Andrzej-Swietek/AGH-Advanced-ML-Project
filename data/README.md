# Data

## Books (`books/`)

| Book | Source | Licence |
|---|---|---|
| J.R.R. Tolkien, *The Lord of the Rings* | `The Lord of the Rings.txt` in the repo root (from the previous group) | copyrighted, do not redistribute |
| Bolesław Prus, *Lalka* (vol. I and II) | wolnelektury.pl TXT | public domain |
| Adam Mickiewicz, *Pan Tadeusz* | wolnelektury.pl TXT | public domain |

- `raw/`: files exactly as downloaded.
- `clean/`: one file per book with the Wolne Lektury header and footer removed and lines longer than 400 characters wrapped. This is the corpus for RAG and for fine-tuning on raw text.
- `parts/`: each book split at paragraph boundaries (8 parts for *Lalka*, 4 for *Pan Tadeusz*). These are the units used for question generation.

Regenerate with `python scripts/prepare_books.py data/books`.

## Questions (`qa/`)

- `raw/<book>_partNN.jsonl`: generated output, one file per part.
- `<book>.jsonl`: validated and merged questions, built with `python scripts/build_qa.py data`.
- `rejected.jsonl`: records dropped by validation.

Generation: Claude Sonnet 5.5 (`claude-sonnet-5-5`), one agent per part. The agent read the whole part and wrote trivia pairs spread evenly across it. Each record carries a verbatim `evidence` quote.

Validation (`scripts/build_qa.py`) keeps a record only when:
- all required fields are present,
- the answer has at most 8 words,
- the paraphrase differs from the question,
- the evidence quote occurs in the source part (whitespace, quotes, dashes and case are normalised before matching),
- the question is not a duplicate.

### Record fields

| Field | Meaning |
|---|---|
| `id` | `<book>-NNNN` |
| `book`, `part` | where the fact comes from |
| `question` | trivia question in Polish, used for fine-tuning on question-answer pairs |
| `paraphrase` | the same fact reworded; ask this for the `test` split |
| `answer`, `aliases` | reference answer and other accepted forms |
| `evidence` | verbatim quote from the book that supports the answer |
| `category` | `postać`, `miejsce`, `przedmiot`, `liczba`, `czas`, `relacja`, `wydarzenie`, `cytat` or `inne` |
| `split` | `train` or `test`; the test split is stratified by part, seed 42 |

LOTR questions (`qa/lotr.jsonl`) are the previous group's 169 human-written questions, converted with `python scripts/convert_lotr.py lotr_trivia.csv data/qa/lotr.jsonl`. They are all in the test split, have no paraphrase or evidence, and parenthesised alternatives became aliases. 63 of them (films, Tolkien's writing) cannot be answered from the book text; they have `in_book: false` and are skipped by default.

### Counts

| Book | Total | Train | Test (asked) |
|---|---|---|---|
| lotr | 169 | 0 | 106 (`in_book`) |
| lalka | 560 | 416 | 144 |
| pan-tadeusz | 540 | 392 | 148 |

LOTR has no training pairs yet. Generate them from the book text the same way as for the other books before fine-tuning.

## Scoring (`scripts/common.py`)

Every metric takes the best match over `answer` and `aliases`:

- `exact`: normalised strings are equal (case, punctuation and a leading English article are ignored).
- `contains`: one string contains the other. This is the previous group's metric, kept for comparison.
- `lenient`: every content word of the gold answer appears in the prediction, allowing Polish inflection endings ("Izabelinem" matches "Izabelin"). This is the main metric.
- `f1`: SQuAD-style token F1 on stems.

The answers have not been checked by a human yet. Review the test split by hand before reporting results.
