# RAG vs fine-tuning: book trivia benchmark

Compares a bare model, the same model with RAG and a fine-tuned model on trivia about
*The Lord of the Rings*, *Lalka* and *Pan Tadeusz*. Data and metrics: [`data/README.md`](data/README.md).

## Layout

| Path | Contents |
|---|---|
| `src/ragvsft/` | the package; notebooks only import it |
| `tests/` | unit tests (no GPU needed) |
| `data/` | book texts and questions |
| `notebooks/colab_benchmark.ipynb` | Colab runs: bare and RAG for several models, results table |

`generation` and `retrieval` need the `gpu` extra; every other module is plain Python.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"    # data tools and tests
pip install -e ".[gpu]"    # models and embeddings
```

## Commands

```bash
ragvsft prepare-books      # clean book texts and split them into parts
ragvsft build-qa           # validate and merge generated questions
ragvsft convert-lotr       # previous group's LOTR CSV to data/qa/lotr.jsonl
ragvsft eval --setting bare --model Qwen/Qwen3.5-2B
ragvsft eval --setting rag --model google/gemma-4-E2B-it --books lalka pan-tadeusz
ragvsft eval --setting completion --model deepseek-ai/deepseek-llm-7b-base --adapter cwestbrook/lotrdata --quantisation 8bit --books lotr
ragvsft eval --setting rag --model Qwen/Qwen3.5-2B --dry-run    # print prompts, no GPU
```

Results are written to `outputs/<setting>/<model>/` (`predictions.jsonl`, `summary.json`).

## Checks

```bash
pytest
mypy src tests
```
