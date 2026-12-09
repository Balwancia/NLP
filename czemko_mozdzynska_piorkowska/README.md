# RAG framework comparison - Phase 2 (Czemko, Móżdżyńska, Piórkowska)

Proof of concept, exploratory data analysis and report for the comparison of RAG frameworks
(Haystack, RAGFlow) on Qasper and HotpotQA.

```
poc_pipeline/   data_loader.py, pipeline.py, evaluations.py, run_poc.py   (Haystack BM25 RAG + LLM)
eda.py          exploratory data analysis for Qasper and HotpotQA -> eda_outputs/
project-proposal.tex, *.pdf   the report
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Reproduce the PoC number (Qasper, 50 questions, seed 42)

The generator is `Qwen/Qwen3.5-9B` through the Hugging Face serverless API, so you need a token
(https://huggingface.co/settings/tokens) with inference permission. Never commit it.

```bash
export HF_TOKEN=hf_xxx            # PowerShell: $env:HF_TOKEN="hf_xxx"
cd poc_pipeline
python run_poc.py
```

It prints mean token F1 and mean reply time, and writes `poc_pipeline/results/poc_predictions.json`
(all 50 answers) and `poc_pipeline/results/poc_summary.json` (F1, latency, index time, wall time,
hardware). A local alternative is Ollama (see the comment in `pipeline.py`).

## 2. Reproduce the EDA

```bash
python eda.py            # writes eda_outputs/*.csv and the three eda_*_w4.png figures
```

Downloads Qasper, HotpotQA and two tokenizers from Hugging Face on first run.

