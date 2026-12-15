# Data

## Books (`books/`)

| Book | Source | Licence |
|---|---|---|
| J.R.R. Tolkien, *The Lord of the Rings* | the previous group's repository | copyrighted, do not redistribute |
| Bolesław Prus, *Lalka* (vol. I and II) | wolnelektury.pl | public domain |
| Adam Mickiewicz, *Pan Tadeusz* | wolnelektury.pl | public domain |

- `raw/`: files as downloaded.
- `clean/`: one text per book, Wolne Lektury header and footer removed, long lines wrapped. Corpus for RAG and fine-tuning.
- `parts/`: each book split at paragraph boundaries, the unit for question generation.

Rebuild with `ragvsft prepare-books`.

## Questions (`qa/`)

- `raw/<book>_partNN.jsonl`, `raw/<book>_partNN_r2.jsonl`: generated questions, two rounds per part; round 2 asks about facts that round 1 skipped.
- `<book>.jsonl`: validated and merged questions (`ragvsft build-qa`).
- `rejected.jsonl`: records dropped by validation.
- `source/lotr_trivia.csv`: the previous group's LOTR questions, converted to `lotr.jsonl` with `ragvsft convert-lotr`.

Questions for *Lalka* and *Pan Tadeusz* were generated with an LLM (Claude Sonnet 5.5), one book part at a time, and each record carries a verbatim `evidence` quote. A record is kept only when:

- all fields are present and the answer has at most 8 words,
- the paraphrase differs from the question,
- the evidence quote occurs in the source part (quotes, dashes, whitespace and case normalised),
- neither the question nor the fact (answer plus evidence) is a duplicate.

The test split is a fixed sample of round-1 questions, stratified by part (seed 42); round 2 only adds training questions. Test questions are asked in their `paraphrase` wording, so a fine-tuned model has seen the fact but not the test sentence.

The 169 LOTR questions are human-written and all belong to the test split. 63 of them are about the films or Tolkien's writing and cannot be answered from the book; they have `in_book: false` and are skipped by default.

### Fields

| Field | Meaning |
|---|---|
| `id` | `<book>-pNN-rK-NNN` (part, round, index); LOTR: `lotr-NNNN` |
| `book`, `part` | where the fact comes from |
| `question` | trivia question, used for fine-tuning on question-answer pairs |
| `paraphrase` | the same fact reworded; asked for the test split |
| `answer`, `aliases` | reference answer and other accepted forms |
| `evidence` | verbatim quote from the book that supports the answer |
| `category` | `postać`, `miejsce`, `przedmiot`, `liczba`, `czas`, `relacja`, `wydarzenie`, `cytat` or `inne` |
| `split` | `train` or `test` |
| `in_book` | `false` for LOTR questions that the book text cannot answer |

### Counts

| Book | Total | Train | Test (asked) |
|---|---|---|---|
| lotr | 169 | 0 | 106 |
| lalka | 1120 | 976 | 144 |
| pan-tadeusz | 1080 | 932 | 148 |

LOTR has no training questions yet, so LOTR is fine-tuned on the book text only (`ragvsft finetune --data text`). The answers have not been reviewed by a human; review the test split before reporting results.

## Scoring (`ragvsft.scoring`)

Each metric takes the best match over `answer` and `aliases`.

- `exact`: normalised strings are equal (case, punctuation and a leading English article ignored).
- `contains`: one string contains the other; the previous group's metric, kept for comparison.
- `lenient`: every content word of the gold answer appears in the prediction, Polish inflection allowed ("Izabelinem" matches "Izabelin"). Main metric.
- `f1`: SQuAD-style token F1 on stems.
