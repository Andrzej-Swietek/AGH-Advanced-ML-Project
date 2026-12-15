# RAG vs fine-tuning: book trivia benchmark

Compares a bare model, the same model with RAG, a fine-tuned model and a fine-tuned model with RAG on trivia about
*The Lord of the Rings*, *Lalka* and *Pan Tadeusz*. Data and metrics: [`data/README.md`](data/README.md).

## Layout

| Path | Contents |
|---|---|
| `src/ragvsft/` | the package; notebooks only import it |
| `src/ragvsft/finetune/` | LoRA fine-tuning: data, token encoding, step plan (plain Python); model, loop, run (GPU) |
| `tests/` | unit tests (no GPU needed) |
| `data/` | book texts and questions |
| `notebooks/colab_benchmark.ipynb` | Colab runs: bare, RAG, LoRA fine-tuning, fine-tuned and fine-tuned + RAG, results table |

`generation`, `retrieval.build_indexes` and `finetune.{model,loop,run}` need the `gpu` extra; every other module is
plain Python.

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

ragvsft finetune --model Qwen/Qwen3.5-2B --dry-run               # training data counts and samples, no GPU
ragvsft finetune --model Qwen/Qwen3.5-2B                         # LoRA on QA pairs -> adapters/Qwen__Qwen3.5-2B/qa
ragvsft finetune --model Qwen/Qwen3.5-2B --data qa text --batch-size 4 --gradient-accumulation 4
ragvsft eval --setting bare --model Qwen/Qwen3.5-2B --adapter adapters/Qwen__Qwen3.5-2B/qa    # fine-tuned
ragvsft eval --setting rag --model Qwen/Qwen3.5-2B --adapter adapters/Qwen__Qwen3.5-2B/qa     # fine-tuned + RAG
ragvsft compare --metric lenient --save outputs/comparison.md
```

Results are written to `outputs/<setting>/<model>/` (`predictions.jsonl`, `summary.json`).

## Fine-tuning

`ragvsft finetune` trains a LoRA adapter on every linear layer of the decoder (vision and audio towers of multimodal
checkpoints are left out) with a plain PyTorch loop. The adapter goes to `adapters/<model>/<data>/` with
`training.json`: settings, data counts and the loss after every optimiser step.

- `--data qa`: question-answer pairs in the bare setting's chat prompt; the loss covers only the answer.
  `--facts all` (default) adds the facts of the test questions in their `question` wording, while the test asks
  the `paraphrase`; `--facts train` uses the train split only. LOTR has no training questions.
- `--data text`: 200-word windows of the book (unsupervised fine-tuning, as in the previous group's LOTR adapter).
- `--prompt-format completion` trains on `Question: ... Answer:` for base models; evaluate with `--setting completion`.
- `--quantisation 4bit` gives QLoRA; evaluate with the same `--quantisation`.
- Precision is bf16 on GPUs that support it (L4, A100) and fp16 on a T4.

`compare` names each run by method: `bare`, `rag`, `finetuned[<adapter>]` (bare prompt with the adapter) and
`finetuned[<adapter>]+rag`.

## Checks

```bash
pytest
mypy src tests
```
