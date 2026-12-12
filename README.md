# Enterprise Migration Copilot

Paste legacy SQL, HiveQL, PL/SQL or a T-SQL stored procedure. Get back PySpark code, a validation score, a risk report and a list of things a human still needs to check.

**Try it:** [enterprise-migration-copilot.vercel.app](https://enterprise-migration-copilot.vercel.app)
(The backend runs on a free tier and sleeps when idle, so the first request can take a minute.)

---

## The problem

Banks and other large companies still run thousands of data pipelines written in Oracle PL/SQL, SQL Server stored procedures and Hive. Moving them to Spark by hand takes months, costs a lot, and one wrong rewrite can quietly corrupt financial data.

## What this does

You paste a script and the tool:

1. **Detects the language** (SQL, HiveQL, PL/SQL or stored procedure) and parses it.
2. **Generates PySpark** using a small language model I fine-tuned for this task.
3. **Validates the result**: valid Python, real DataFrame operations, and the source tables actually appear in the output.
4. **Flags sensitive data** such as PAN numbers, card numbers and emails, and gives a risk score from 0 to 10.
5. **Lists what needs manual review**: cursors, exception blocks, temp tables, and anti-patterns like `collect()` on large data.

Example: a procedure that selects `pan_number`, `credit_card` and `email` comes back with a **HIGH** risk rating and a note to mask those columns before writing to storage. A plain `GROUP BY` query comes back **LOW** with a validation score of 100.

---

## How it works

```
Source script
     │
     ▼
Parser ──────────► common intermediate format (same shape for all 4 languages)
     │
     ▼
Analyzer ────────► complexity, procedural constructs, review effort
     │
     ▼
Retriever (RAG) ─► relevant PySpark patterns from a small knowledge base
     │
     ▼
Migrator ────────► fine-tuned model writes the PySpark
     │
     ▼
Validator / Reviewer / Optimizer / Risk ──► score, anti-patterns, PII, risk
     │
     ▼
PySpark + validation + risk report + migration notes
```

The agents are wired together with LangGraph. If one step fails, the pipeline reports it instead of crashing.

**Parsing.** `sqlglot` handles SQL and HiveQL. PL/SQL and T-SQL are parsed in two passes: regex finds procedural constructs (cursors, `BULK COLLECT`, `TRY/CATCH`, `MERGE`), then `sqlglot` parses the SQL inside.

**Retrieval.** Fine-tuning teaches the model the general pattern; retrieval hands it the exact PySpark equivalent for niche constructs like `LATERAL VIEW EXPLODE`. It combines vector search (ChromaDB) with keyword search (BM25).

---

## The model and the data

No public SQL→PySpark dataset existed, so I built one using **knowledge distillation**: a large model teaches, a small one learns.

**Dataset: 1,312 validated pairs** ([on Hugging Face](https://huggingface.co/datasets/praveends/enterprise-migration-dataset))

- 300 hand-crafted examples generated with Claude.
- About 1,500 more generated locally with a small Ollama model, to scale up.
- Every pair passed a 7-check validator (required fields, valid language and difficulty, minimum length, `ast.parse`, real DataFrame operations, no placeholders, source-to-output table alignment). About 80% of the local batch passed.
- Four languages × four difficulty levels, roughly balanced.

**Fine-tuning.** I trained three small open models with LoRA on a free Colab T4 GPU. Only the adapters are saved (12–25 MB each).

| Model | Adapter | Eval loss | Training time |
|---|---|---|---|
| DeepSeek-Coder 1.3B | 25 MB | 0.329 | 19 min |
| Qwen2.5-Coder 1.5B | 17 MB | 0.344 | 21 min |
| Phi-3.5-mini 3.8B | 13 MB | 0.294 | 54 min |

All adapters are on [Hugging Face](https://huggingface.co/praveends).

---

## Results

Tested on **480 held-out scripts** the models never saw during training (120 per language). A script passes only if the output is valid Python, uses real DataFrame operations, **and** covers the source tables.

| Model | SQL | HiveQL | PL/SQL | Stored proc | Overall |
|---|---|---|---|---|---|
| Base models (all three) | 0% | 0% | 0% | 0% | 0% |
| DeepSeek 1.3B fine-tuned | 29% | 32% | 27% | 20% | 27% |
| Qwen 1.5B fine-tuned | 48% | 61% | 50% | 22% | 45% |
| **Phi-3.5-mini fine-tuned** | **64%** | **74%** | **57%** | **32%** | **57%** |

- Base models score 0% because they ignore the prompt format and answer in prose. Fine-tuning teaches both the format and the task.
- Stored procedures are the hardest: T-SQL has a lot of procedural setup that doesn't map neatly to DataFrames.
- For reference, Claude Sonnet scored 98% on a separate 50-script sample. The fine-tuned models are well behind a frontier model, but they run at zero inference cost.

Details are in [`benchmark/`](benchmark/), including the failure analysis.

---

## Live deployment (all free tier)

| Part | Where |
|---|---|
| Frontend (React) | Vercel |
| API (FastAPI) | Render |
| Model inference | Hugging Face Space on free GPU |

Render's free tier has 512 MB of RAM, so the deployed API (`backend/main_lite.py`) runs the agents in sequence and skips retrieval. The full LangGraph pipeline with retrieval (`backend/main.py`) runs locally. The Hugging Face Space serves the fine-tuned DeepSeek 1.3B model, the one small enough for the free GPU.

---

## Tech stack

- **Parsing:** sqlglot, regex
- **Orchestration:** LangGraph, LangSmith tracing
- **Retrieval:** ChromaDB, BM25, `all-MiniLM-L6-v2` embeddings
- **Fine-tuning:** PEFT/LoRA, TRL `SFTTrainer`, Google Colab
- **Backend:** FastAPI, Pydantic
- **Frontend:** React 18
- **Monitoring:** Prometheus metrics and a Grafana dashboard (via `docker compose`)
- **CI:** GitHub Actions running 43 tests

---

## Repository layout

```
backend/        parsers, agents, RAG, LangGraph pipeline, API, tests
frontend/       React app
dataset_gen/    data generation, validation, merge and upload scripts
finetuning/     Colab notebook and model cards
benchmark/      held-out evaluation, results, failure analysis
monitoring/     Prometheus and Grafana config
```

---

## Run it locally

```bash
# Backend
cd backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                               # add HF_TOKEN (and optionally LANGCHAIN_API_KEY)
uvicorn main:app --reload                          # http://localhost:8000/docs

# Frontend
cd frontend
npm install
npm start                                          # http://localhost:3000

# Tests
cd backend && pytest tests/ -v
```

Optional monitoring: `docker compose up -d` starts Prometheus (9090) and Grafana (3001).

---

## Author

**Praveen Kumar**, data engineer moving into ML engineering.
[LinkedIn](https://linkedin.com/in/praveenkumar993) · [Hugging Face](https://huggingface.co/praveends) · [GitHub](https://github.com/praveenkumar993)
