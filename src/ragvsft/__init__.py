"""Book trivia benchmark comparing a bare LLM, RAG and fine-tuning.

Modules without ML dependencies: books, questions, qa_build, lotr, scoring, prompts, answers, evaluation, cli.
Modules that need the `gpu` extra: generation (Hugging Face models), retrieval (embedding index).
"""
