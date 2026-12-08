# RAG vs fine-tuning: book trivia benchmark

Compares a bare model, the same model with RAG and a fine-tuned model on trivia about several books:
*The Lord of the Rings*, *Lalka* and *Pan Tadeusz* (more to come). Data, the question generation method
and the metrics are described in [`data/README.md`](data/README.md).

## Layout

| Path | Contents |
|---|---|
| `src/ragvsft/` | the typed package; notebooks only import it |
| `tests/` | unit tests for everything that does not need a GPU |
| `data/` | book texts and questions |
| `notebooks/colab_benchmark.ipynb` | Colab runs: smoke test, bare and RAG for several models, results table |

| Module | Responsibility | Needs GPU extra |
|---|---|---|
| `books` | book registry, cleaning, splitting into parts | no |
| `questions` | `Question` record, JSONL I/O, `load_benchmark` | no |
| `qa_build` | validation and merging of generated questions, train/test split | no |
| `lotr` | conversion of the previous group's LOTR CSV | no |
| `scoring` | `exact`, `contains`, `lenient`, `f1` | no |
| `prompts` | bare, RAG and completion prompts (PL/EN) | no |
| `evaluation` | `BareAnswerer`, `RagAnswerer`, `CompletionAnswerer`, `evaluate`, saved runs | no |
| `generation` | `ChatModel`: Hugging Face loading (4/8-bit, LoRA adapter), batched greedy generation | yes |
| `retrieval` | word-window chunking, `PassageIndex`, `build_indexes` | yes |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # data tools and tests, no GPU needed
pip install -e ".[gpu]"          # models and embeddings
```

## Commands

```bash
ragvsft prepare-books                          # data/books/raw -> clean texts and parts
ragvsft build-qa                               # data/qa/raw/*.jsonl -> data/qa/<book>.jsonl
ragvsft convert-lotr                           # data/qa/source/lotr_trivia.csv -> data/qa/lotr.jsonl
ragvsft eval --setting bare --model Qwen/Qwen3.5-2B
ragvsft eval --setting rag --model google/gemma-4-E2B-it --books lalka pan-tadeusz
ragvsft eval --setting completion --model deepseek-ai/deepseek-llm-7b-base --adapter cwestbrook/lotrdata --quantisation 8bit --books lotr
ragvsft eval --setting rag --model Qwen/Qwen3.5-2B --dry-run   # show prompts without a GPU
```

Results go to `outputs/<setting>/<model>/` (`predictions.jsonl` and `summary.json`).

## Checks

```bash
pytest
mypy src tests        # strict mode
```
