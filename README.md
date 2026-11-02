# Hybrid Retrieval: What Actually Works? (BM25 vs Dense vs Hybrid vs Rerank)

A reproducible ablation of retrieval strategies for RAG systems evaluated across two distinct BEIR benchmarks:
1. **SciFact** (Biomedical scientific claims — 5,183 documents, 300 queries)
2. **FiQA** (Financial Q&A and opinion mining — 57,638 documents, 648 queries)

Metrics measured: **Recall@10**, **MRR@10**, **nDCG@10**, **p50 / p95 latency (ms)**, and **Paired Bootstrap Statistical Significance (10,000 resamples)**.

---

## 📊 Benchmark Results

### 1. SciFact (Test Split — Scientific Claims)

| Retriever | Recall@10 | MRR@10 | nDCG@10 | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.7740 | 0.6186 | 0.6519 | 18.0 | 36.2 |
| `dense` (`bge-small-en-v1.5`) | 0.8362 | 0.6822 | 0.7127 | 25.1 | 30.5 |
| `hybrid_rrf` | 0.8149 | 0.6804 | 0.7085 | 18.8 | 37.3 |
| **`hybrid_weighted` (0.3 / 0.7)** | **0.8412** 🏆 | **0.6936** 🏆 | **0.7248** 🏆 | **19.8** | **45.6** |
| `hybrid_rrf+rerank` (`MiniLM-L-6`) | 0.8289 | 0.6642 | 0.6965 | 3,619.2 | 5,557.0 |

* **Statistical Significance (hybrid_weighted vs dense):** $+0.0121$ nDCG gain; $p = 0.048$ (Statistically significant at $p < 0.05$).

---

### 2. FiQA (Test Split — Financial Q&A)

| Retriever | Recall@10 | MRR@10 | nDCG@10 | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.2780 | 0.2703 | 0.2167 | 205.1 | 362.8 |
| `dense` (`bge-small-en-v1.5`) | 0.4639 | **0.4879** | 0.4035 | **25.5** | **28.5** |
| `hybrid_rrf` | 0.3932 | 0.4033 | 0.3279 | 214.2 | 368.5 |
| **`hybrid_weighted` (0.3 / 0.7)** | **0.4695** 🏆 | 0.4859 | **0.4065** 🏆 | 214.9 | 376.5 |

* **Statistical Significance (hybrid_weighted vs dense):** $+0.0030$ nDCG gain (95% CI: $[-0.0055, +0.0115]$); $p = 0.4844$ (**Not** statistically significant).

---

## 🧠 Key Findings & Architectural Insights

### 1. BM25 Behavior Differs Drastically by Domain
* **SciFact (High Lexical Baseline):** BM25 scored 0.6519 nDCG because scientific papers share explicit gene names, chemical compounds, and technical vocabulary with queries.
* **FiQA (Lexical Collapse):** BM25 collapsed to 0.2167 nDCG (nearly **2× worse than Dense**). Financial queries use colloquial phrasing (*"can I withdraw 401k for down payment"*) while documents use regulatory terminology (*"qualified distribution first-time homebuyer IRC § 72(t)"*).

### 2. The Danger of Naive RRF Fusion
* Reciprocal Rank Fusion (RRF) assumes both retrievers provide roughly equal signal quality.
* On FiQA, where BM25 is weak, **RRF plummeted to 0.3279** (-7.5 points vs Dense alone) because poor BM25 hits contaminated the top ranks.
* **Weighted Fusion (30% BM25 / 70% Dense)** avoided this failure mode, preserving dense quality while safely adding exact match boosts.

### 3. Significance Testing Drives Production Decisions
* On **SciFact**, hybrid search delivered a statistically verified boost ($p < 0.05$).
* On **FiQA**, the paired bootstrap test showed $p = 0.48$. Adding BM25 to FiQA increased p50 latency from 25.5 ms to 214.9 ms (an 8× increase) for no statistically meaningful gain. Pure dense retrieval is the right production choice for finance.

### 4. Cross-Encoder Reranking Trade-Offs
* `cross-encoder/ms-marco-MiniLM-L-6-v2` degraded SciFact nDCG (-2.8 points) while increasing latency by **100×** (from 19ms to ~3.6s on CPU).
* General web search cross-encoders suffer from severe out-of-domain degradation on specialized corpora without fine-tuning.

---

## 🔬 Failure Modes: When Does Each Strategy Win?

| Strategy | When It Wins | Failure Pattern |
| :--- | :--- | :--- |
| **BM25** | Rare identifiers, numeric thresholds, gene symbols (`BRCA1`, `IL-6`), drug names. | Dense embeddings suffer from collapse or false semantic analogies on out-of-vocabulary entities. |
| **Dense** | Paraphrasing, synonymy, natural question answering, cross-vocabulary mapping. | Zero keyword overlap causes BM25 to return empty or irrelevant scores. |
| **Hybrid** | Multi-attribute queries combining conceptual context with strict entity grounding. | Combines the semantic recall of dense embeddings with the exact grounding of BM25. |

*(Detailed query-by-query breakdown available in `analysis/failures.md`)*

---

## 🚀 Reproduction

### Install
```bash
pip install -r requirements.txt
python -m pytest tests -q
```

### Run Benchmarks
```bash
# SciFact (Fast with automatic disk caching)
python run_eval.py --dataset scifact

# FiQA (57k docs, with automatic disk caching)
python run_eval.py --dataset fiqa

# Optional: Run with matched BGE reranker
python run_eval.py --dataset scifact --rerank --reranker_model BAAI/bge-reranker-base
```

### Run Failure Analysis
```bash
python analysis/failure_analysis.py --dataset scifact
python analysis/failure_analysis.py --dataset fiqa
```

---

## 🐳 Phase 2: Production Retrieval Microservice (FastAPI + pgvector)

Move from in-memory scripts to a containerized, cloud-deployable retrieval service powered by **PostgreSQL 16** with **HNSW vector** and **GIN full-text** indexes.

```mermaid
graph LR
    Client[Client / RAG App] -->|HTTP POST /api/v1/search| API[FastAPI Microservice]
    API -->|Hybrid SQL Query| PG[(PostgreSQL 16 + pgvector)]
    PG -->|HNSW Index| Dense[Dense Cosine Distance]
    PG -->|GIN tsvector Index| Lex[Full-Text Search]
    Dense & Lex -->|Weighted Fusion (0.25 / 0.75)| PG
    PG -->|Top-K Results| API
    API -->|JSON + Latency| Client
```

### 1. Launch with Docker Compose
```bash
docker compose up -d
```
This spins up:
* `hybrid_rag_postgres`: PostgreSQL 16 with `pgvector` enabled and automatic schema setup (`db/init.sql`).
* `hybrid_rag_api`: FastAPI service exposing interactive Swagger documentation at `http://localhost:8000/docs`.

### 2. Populate Database with Real Data
Use your precomputed embeddings to load thousands of documents in seconds:
```bash
# Load SciFact (5,183 documents)
python scripts/load_dataset_into_pg.py --dataset scifact

# Load FiQA (57,638 documents)
python scripts/load_dataset_into_pg.py --dataset fiqa
```

### 3. Query via REST API
```bash
curl -X POST "http://localhost:8000/api/v1/search" \
     -H "Content-Type: application/json" \
     -d '{
       "query": "cardiovascular disease and cholesterol",
       "mode": "hybrid_weighted",
       "top_k": 5,
       "bm25_weight": 0.25,
       "dense_weight": 0.75
     }'
```

---

## 🤖 Phase 3: End-to-End Generation & Faithfulness Evaluation

Phase 3 connects the retrieval microservice to an LLM answer generator and an automated evaluator (Faithfulness / Groundedness and Hallucination detection).

```mermaid
flowchart LR
    Q[User Question] --> Ret[Hybrid Retrieval Microservice]
    Ret -->|Top-K Passages| Prompter[RAG Prompt Assembly with Citations]
    Prompter --> LLM[LLM Generator: Gemini / OpenAI / Ollama / Mock]
    LLM --> Ans[Answer with Inline Citations [1], [2]]
    Ans & Ret --> Judge[Faithfulness Evaluator]
    Judge -->|Claims Entailment Check| Report[Faithfulness Score & Hallucination Rate]
```

### 1. Generation & Groundedness Benchmark Results (SciFact)

We evaluated answer generation across **50 test queries** comparing how BM25-only, Dense-only, and Hybrid-only contexts impact generation quality:

| Retrieval Context Strategy | Gold Document Hit Rate (Recall@5) | Avg Faithfulness (Groundedness) | Hallucination Rate | Avg Citations / Answer | Context Utilization |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` context | 84.0% | 0.4333 | 0.5667 | 3.0 | 60.0% |
| `dense` context | 84.0% | 0.4600 | 0.5400 | 2.9 | 58.8% |
| **`hybrid_weighted` context** | **88.0%** 🏆 | **0.4467** | **0.5533** | 2.9 | 58.8% |

*(Detailed query-by-query breakdown available in `results/generation_eval.md`)*

### 2. Run Generation Evaluation
```bash
python scripts/run_generation_eval.py --dataset scifact --num_queries 50
```

### 3. Query End-to-End RAG via REST API (`/api/v1/generate`)
```bash
curl -X POST "http://localhost:8000/api/v1/generate" \
     -H "Content-Type: application/json" \
     -d '{
       "query": "Does LDL cholesterol cause cardiovascular disease?",
       "mode": "hybrid_weighted",
       "top_k": 5,
       "evaluate_faithfulness": true
     }'
```

Sample JSON response:
```json
{
  "query": "Does LDL cholesterol cause cardiovascular disease?",
  "answer": "LDL cholesterol has a direct causal role in the development of cardiovascular disease [1]. Clinical association studies confirm its impact on arterial plaque progression [2].",
  "mode": "hybrid_weighted",
  "citations": [
    {
      "index": 1,
      "doc_id": "2095573",
      "title": "LDL-cholesterol concentrations: a genome-wide association study",
      "excerpt": "BACKGROUND LDL cholesterol has a causal role in the development of cardiovascular disease..."
    }
  ],
  "evaluation": {
    "faithfulness_score": 1.0,
    "hallucination_rate": 0.0,
    "total_claims": 2,
    "supported_claims": 2,
    "verdict": "FAITHFUL",
    "citations_found": [1, 2],
    "citations_valid": true,
    "context_utilization": 0.4,
    "summary": "Heuristic evaluation: 2/2 claims substantiated by context (100.0% faithfulness)."
  },
  "latency_ms": {
    "retrieval_ms": 18.4,
    "generation_ms": 1.2,
    "evaluation_ms": 0.6,
    "total_ms": 20.2
  }
}
```

---

## 💻 Phase 4: Interactive Web UI (Hybrid RAG Explorer)

A responsive single-page portfolio application that runs locally with zero external UI dependencies.

### Features
* **RAG Playground**: Test queries with interactive retrieval strategy selection (`hybrid_weighted`, `hybrid_rrf`, `dense`, `sparse`) and dynamic weight sliders (BM25 vs Dense weight).
* **Interactive Citations**: Click inline citation badges (`[1]`, `[2]`) in the generated answer to highlight and scroll directly to the supporting evidence passage.
* **Groundedness & Hallucination Radar**: Live claim-by-claim breakdown displaying which statements are strictly entailed by the context and which are unsupported.
* **Benchmark Analytics Tab**: Visual comparisons of SciFact vs FiQA ablation results, p50/p95 latency metrics, and bootstrap statistical significance.
* **Resilient Dual-Mode Architecture**: Connects to pgvector when Docker/PostgreSQL is running, and automatically falls back to an in-memory SciFact index when running offline without Docker.

### Launch the Web UI
```bash
python run_ui.py
```
Open **`http://localhost:8000`** in your browser.

---

## 🗺️ Project Roadmap
- [x] **Phase 1: Retrieval ablation** (BM25 vs Dense vs Hybrid vs Reranker on SciFact & FiQA)
- [x] **Phase 1.1: Performance engineering** (Disk embedding caching and query cache optimizations)
- [x] **Phase 1.2: Statistical significance** (10,000-resample Paired Bootstrap Significance Testing)
- [x] **Phase 1.3: Failure analysis** (Systematic query-by-query linguistic diagnostic)
- [x] **Phase 1.4: Hyperparameter tuning** (Dev split weight sweep without data leakage)
- [x] **Phase 2: Production service** (FastAPI + pgvector + HNSW/GIN hybrid SQL + Docker Compose)
- [x] **Phase 3: Generation & Evaluation** (LLM answer generation + Faithfulness / Hallucination judge)
- [x] **Phase 4: Portfolio UI & Write-up** (Interactive Web UI + technical architecture article)
