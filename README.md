# FinHybridRAG-BEIR

**First-Principles Hybrid Retrieval, Asymmetric Fusion Analysis, and Citation-Audited Financial RAG**

[![Live App](https://img.shields.io/badge/Live_Demo-Streamlit_Cloud-10B981?style=for-the-badge&logo=streamlit&logoColor=white)](https://finhybridrag-beir.streamlit.app/)
[![Artifacts](https://img.shields.io/badge/Index_Artifacts-Hugging_Face-F59E0B?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/theonlyeagle/finhybridrag-beir-artifacts)
[![Dataset](https://img.shields.io/badge/Benchmark-BEIR_FiQA_(648_Queries)-38BDF8?style=for-the-badge)](https://github.com/beir-cellar/beir)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Inference](https://img.shields.io/badge/Cloud_Runtime-ONNX_FastEmbed-818CF8?style=for-the-badge)](https://github.com/qdrant/fastembed)

FinHybridRAG-BEIR is an end-to-end financial retrieval and citation-audited Retrieval-Augmented Generation (RAG) system written from first principles, without LangChain, LlamaIndex, or managed vector databases. Dense vector search, rank fusion, and citation verification are written directly in Python and NumPy; sparse BM25 uses the `bm25s` library. **Eleven retrieval and reranking configurations** are benchmarked on the complete **BEIR FiQA-2018** test split (**57,638 documents**, **648 test queries**, **1,706 relevance judgments**), and the system is deployed as a web application on free-tier cloud hosting.

| Resource | Link |
| :--- | :--- |
| Live web application | https://finhybridrag-beir.streamlit.app/ |
| Runtime index artifacts (Hugging Face) | https://huggingface.co/datasets/theonlyeagle/finhybridrag-beir-artifacts |
| Source code | https://github.com/StreamlinedTachyon/FinHybridRAG-BEIR |

<!-- Add a "Video demonstration (YouTube)" row to the table above once the video is uploaded. -->

---

## Contents

- [Highlights](#highlights)
- [Problem Statement and Objectives](#problem-statement-and-objectives)
- [System Architecture](#system-architecture)
- [Methodology](#methodology)
- [Experimental Setup](#experimental-setup)
- [Benchmark Results](#benchmark-results)
- [Findings and Error Analysis](#findings-and-error-analysis)
- [Web Application](#web-application)
- [Repository Structure](#repository-structure)
- [Local Quickstart](#local-quickstart)
- [Reproducing the Benchmark](#reproducing-the-benchmark)
- [Limitations and Future Work](#limitations-and-future-work)
- [References](#references)

---

## Highlights

- **Best configuration:** Weighted Reciprocal Rank Fusion (W-RRF, α = 0.95) of BM25 and `BAAI/bge-small-en-v1.5` reaches **NDCG@10 = 0.4070**, **MRR@10 = 0.4887**, and **Recall@10 = 0.4681** at **36.94 ms** mean CPU latency (see the [latency notes](#benchmark-results)). This is **+75.0% NDCG@10 over BM25** (0.2326).
- **Equal-weight fusion hurts here:** equal RRF (α = 0.50) scores **0.3497**, a **13.3% relative drop** from pure dense BGE (0.4035).
- **Web-trained rerankers did not beat W-RRF:** both cross-encoders lowered aggregate NDCG@10 relative to W-RRF while raising latency **5.1×–15.7×**, although they rescue specific hard queries.
- **Auditable answers:** a regex citation auditor checks every cited document ID against the retrieved top-K pool.
- **Low-memory deployment:** ONNX query encoding (`fastembed`) and chunked `float16` dot-product search run on Streamlit Community Cloud's free 1 GB RAM tier.

---

## Problem Statement and Objectives

A single retriever falls short on financial questions: BM25 misses casual paraphrases, while dense bi-encoders can miss exact company names and numbers. The common fixes, equal-weight fusion and web-trained rerankers, are rarely tested on such text, and unchecked LLM answers can cite sources they never saw.

Given a financial corpus of 57,638 unstructured passages and a natural-language query, the goal is a pipeline that (i) retrieves relevant passages with low CPU latency, (ii) writes a concise answer grounded strictly in that evidence with inline document IDs, and (iii) abstains safely when no supporting evidence exists.

**Constraints**

1. **Zero-black-box transparency:** dense search, rank fusion, and citation verification are written directly in Python and NumPy, with BM25 from `bm25s`.
2. **Zero-cost reproducibility:** open-weight models and free-tier compute only.
3. **Full-split rigor:** evaluation covers all 648 official BEIR FiQA test queries.
4. **Memory-bounded deployment:** the live app must run inside a 1 GB RAM tier.

**Assumptions and scope:** a fixed offline corpus (no live market data) and binary relevance labels. Personalized financial advice is out of scope.

**Objectives**

1. Implement a first-principles retrieval stack pairing Lucene-variant BM25 with exact L2-normalized dense dot-product search.
2. Benchmark sparse, dense, hybrid, and cross-encoder architectures on all 648 queries (NDCG@10, MRR@10, Recall@10, Mean/P95 latency).
3. Analyze the RRF constant *k*, the fusion weight α ∈ [0, 1], and the reranker pool depth K ∈ {20, 50, 100} for accuracy–latency trade-offs.
4. Build a qualitative error taxonomy of where lexical, dense, and reranking methods succeed or fail.
5. Deploy a citation-grounded financial Q&A app with an automated citation auditor, abstention guardrails, and low-RAM ONNX optimization.

---

## System Architecture

```text
                          User Financial Query q
                                    │
                 ┌──────────────────┴──────────────────┐
                 ▼                                     ▼
      [Stage 1: Sparse BM25]               [Stage 2: Dense BGE]
      bm25s, Lucene variant                bge-small-en-v1.5 (ONNX query encoder)
      Top-50 candidates                    Chunked float16 -> float32 dot product
                 │                         Top-50 candidates
                 └──────────────────┬──────────────────┘
                                    ▼
               [Stage 3: Weighted RRF (α = 0.95, k = 60)]
               Top-K evidence pool (default K = 5)
                                    │
                                    ▼
               [Generation: Grounded LLM Synthesis]
               Groq openai/gpt-oss-120b or 20b (T = 0.0, seed = 42)
               Context-only prompt + abstention guardrail
                                    │
                                    ▼
               [Output: Regex Citation Auditor + Streamlit UI]
               VERIFIED / ABSTAINED / UNVERIFIED / HALLUCINATION
```

The two retrievers run one after the other on the same CPU. Cross-encoder reranking (Stages 4 and 5) belongs to the offline evaluation; the app offers it only as an optional local diagnostic in the Retriever Workbench.

---

## Methodology

### Stage 1: Sparse lexical retrieval

All 57,638 FiQA passages are indexed with `bm25s` (`method="lucene"`, English stopwords). The index was built in **5.57 s**.

### Stage 2: Dense retrieval

- Two 384-dimensional bi-encoders are compared: `sentence-transformers/all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5`.
- BGE queries use the official prefix `Represent this sentence for searching relevant passages: `.
- L2-normalized corpus embeddings are stored as a `float16` matrix of shape 57,638 × 384 (**44.3 MB** vs. ≈88.5 MB in `float32`). For unit vectors, the dot product equals cosine similarity.
- Scoring runs in chunks of 16,384 rows to avoid doubling peak RAM:

```math
s_{[a:b]} = \mathrm{float32}\big(E_{[a:b]}\big)\, q, \qquad b = \min(a + 16384,\; N)
```

- Top-k indices are selected in O(N) with `np.argpartition`; only those k are sorted.
- For cloud deployment, PyTorch (`sentence-transformers`) was replaced by ONNX Runtime (`fastembed`) for query encoding, with the same dot-product scoring.

### Stage 3: Weighted Reciprocal Rank Fusion

BM25 scores and cosine similarities lie on different scales, so the lists are fused by rank:

```math
\text{W-RRF}_{\alpha}(d) = \frac{1-\alpha}{k + r_{\text{BM25}}(d)} + \frac{\alpha}{k + r_{\text{BGE}}(d)}
```

Here *r* is the 1-indexed rank of document *d*; a retriever contributes 0 if *d* is absent from its list. The default constant is *k* = 60. Input lists are **top-50** per retriever for the app, rows 3a/3b, and both sweeps, and **top-100** for the exported fusion pools (row 3c and the reranking inputs).

### Stages 4 and 5: Cross-encoder reranking (offline)

| Stage | Cross-encoder | Candidate pool | Pool depth K |
| :---: | :--- | :--- | :---: |
| 4 | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Equal-weight RRF | 20, 50, 100 |
| 5 | `BAAI/bge-reranker-base` | Weighted RRF (α = 0.95) | 20, 50 |

Exported passage text is capped at 2,000 characters, and cross-encoder input is subject to 512-token truncation.

### Grounded synthesis and citation auditing

- **LLM:** Groq API, `openai/gpt-oss-120b` (default) or `openai/gpt-oss-20b`, with `temperature=0.0`, `seed=42`, `max_completion_tokens=1024`, `reasoning_effort="low"`.
- **Context:** the top-K passages, each cut to 1,200 characters.
- **Prompt rules:** answer only from the context, cite `[Doc ID]` inline, and otherwise reply exactly: *"Insufficient evidence in the retrieved financial documents to answer this question."*
- **Auditor:** the regex `\bDoc(?:ument)?\s*#?(\d+)\b` (case-insensitive) extracts cited IDs and compares them with the retrieved pool.

| Status | Meaning |
| :--- | :--- |
| `VERIFIED` | At least one citation, and every cited ID is in the retrieved pool |
| `ABSTAINED` | The answer contains the abstention phrase (or "insufficient evidence") |
| `UNVERIFIED` | No inline citation was found |
| `HALLUCINATION` | At least one cited ID is not in the retrieved pool |
| `RETRIEVAL_ONLY` | No Groq API key is configured, so no answer is synthesized |

- **Output safety:** retrieved passages are passed through `html.unescape` and `html.escape` before rendering, and the LLM answer is HTML-escaped before citation pills are added.

---

## Experimental Setup

| Item | Detail |
| :--- | :--- |
| Dataset | Full BEIR FiQA-2018 benchmark, nothing subsampled |
| Corpus | 57,638 financial documents (27.7 MB Parquet) |
| Queries and judgments | 648 test queries, 1,706 binary qrels (≈2.63 relevant documents per query) |
| First-stage indexing, retrieval benchmarks, ablations | Windows 11 laptop, CPU, Python 3.11 |
| Corpus encoding and batched reranking | Google Colab T4 GPU |
| Deployment | Streamlit Community Cloud (1 GB RAM), `fastembed` (ONNX) |

**Metrics:** NDCG@10, MRR@10, Recall@10, Mean and P95 latency, plus Recall@50 for candidate-pool depth in the α sweep.

```math
\mathrm{NDCG@}k = \frac{1}{\mathrm{IDCG@}k}\sum_{i=1}^{k}\frac{2^{rel_i}-1}{\log_2(i+1)}, \qquad \mathrm{MRR@}k = \frac{1}{|Q|}\sum_{q=1}^{|Q|}\frac{1}{rank_q}
```

Relevance is binary, *rank_q* is the rank of the first relevant document (reciprocal rank is 0 if none is in the top k), and Recall@k is the fraction of a query's relevant documents found in the top k, averaged over queries.

---

## Benchmark Results

All 11 configurations on the full 648-query test split (`results/master_benchmark_v2.csv`):

| System Architecture | Queries | NDCG@10 | MRR@10 | Recall@10 | Mean Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. BM25 (Sparse, `bm25s`) | 648 | 0.2326 | 0.2875 | 0.2955 | 7.73 | 11.80 |
| 2a. Dense (`all-MiniLM-L6-v2`) | 648 | 0.3687 | 0.4451 | 0.4413 | 47.26 | 53.02 |
| 2b. Dense (`bge-small-en-v1.5`) | 648 | 0.4035 | 0.4879 | 0.4639 | 84.63\* | 95.88\* |
| 3a. Hybrid RRF (BM25 + MiniLM, α = 0.50) | 648 | 0.3484 | 0.4201 | 0.4320 | 55.13 | 62.12 |
| 3b. Hybrid RRF (BM25 + BGE, α = 0.50) | 648 | 0.3497 | 0.4180 | 0.4322 | 92.48\* | 104.47\* |
| **3c. Weighted RRF (BM25 + BGE, α = 0.95)** | **648** | **0.4070** | **0.4887** | **0.4681** | **36.94\*** | **67.48\*** |
| 4. Hybrid + MiniLM Rerank (K = 20) | 648 | 0.3702 | 0.4428 | 0.4391 | 190.09† | 220.30† |
| 4. Hybrid + MiniLM Rerank (K = 50) | 648 | 0.3743 | 0.4435 | 0.4529 | 336.50† | 394.04† |
| 4. Hybrid + MiniLM Rerank (K = 100) | 648 | 0.3706 | 0.4404 | 0.4474 | 580.52† | 683.62† |
| 5. Weighted + BGE-Reranker-Base (K = 20) | 648 | 0.3751 | 0.4432 | 0.4630 | 192.73† | 245.88† |
| 5. Weighted + BGE-Reranker-Base (K = 50) | 648 | 0.3489 | 0.4174 | 0.4324 | 426.41† | 513.48† |

**Latency notes**

- \* Rows 2b and 3b were timed in the multi-model batch harness (`src/evaluate_retrievers.py`) with both bi-encoders held in CPU RAM. Row 3c was timed in a standalone run (`src/weighted_rrf_ablation.py`) covering BM25 + BGE top-100 retrieval; the fusion step itself is outside that timer. The 2b/3b and 3c latencies therefore come from different run conditions.
- † CPU retrieval time plus Colab T4 GPU reranking time (FP16 autocast for Stage 5). Stage 4 builds on the equal-RRF run's retrieval time and Stage 5 on the weighted-RRF run's. Each P95 value is the retrieval P95 plus the GPU P95.
- GPU reranking runs: Stage 4 scored 648 × 100 pairs (27,795 unique documents) in 317.4 s; Stage 5 scored 648 × 50 pairs in 253.5 s.

### Architecture comparison (report Fig. 2)

<p align="center">
  <img src="results/plots/fig1_master_comparison_v2.png" alt="NDCG@10, MRR@10 and Recall@10 across all 11 architectures" width="720">
</p>

### Weighted RRF α sweep (report Fig. 3)

<p align="center">
  <img src="results/plots/fig4_weighted_rrf_alpha.png" alt="Weighted RRF alpha sweep" width="720">
</p>

α is the dense (BGE) weight, swept over top-50 input lists with *k* = 60 on the 648 test queries (`results/weighted_rrf_ablation.csv`):

| α | NDCG@10 | MRR@10 | Recall@10 | Recall@50 |
| :---: | :---: | :---: | :---: | :---: |
| 0.00 (pure BM25) | 0.2326 | 0.2875 | 0.2955 | 0.4462 |
| 0.30 | 0.3097 | 0.3829 | 0.3721 | 0.4462 |
| 0.50 (equal RRF) | 0.3497 | 0.4180 | 0.4322 | 0.6202 |
| 0.60 | 0.3647 | 0.4336 | 0.4479 | **0.6316** |
| 0.70 | 0.3765 | 0.4473 | 0.4549 | 0.6211 |
| 0.75 | 0.3837 | 0.4561 | 0.4596 | 0.6211 |
| 0.80 | 0.3890 | 0.4616 | 0.4647 | 0.6211 |
| 0.85 | 0.3962 | 0.4683 | **0.4709** | 0.6211 |
| 0.90 | 0.3985 | 0.4744 | 0.4680 | 0.6211 |
| **0.95** | **0.4073** | **0.4882** | 0.4694 | 0.6211 |
| 1.00 (pure BGE) | 0.4035 | 0.4879 | 0.4639 | 0.6211 |

The sweep value at α = 0.95 (NDCG@10 = 0.4073) differs slightly from row 3c (0.4070) because row 3c evaluates the exported pool fused from top-100 input lists.

### RRF smoothing constant *k* (equal-weight BM25 + BGE)

| *k* | 1 | 10 | 30 | 60 | 100 | 150 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| NDCG@10 | 0.3666 | 0.3616 | 0.3513 | 0.3497 | 0.3487 | 0.3478 |
| MRR@10 | 0.4278 | 0.4235 | 0.4191 | 0.4180 | 0.4174 | 0.4171 |
| Recall@10 | 0.4536 | 0.4542 | 0.4358 | 0.4322 | 0.4309 | 0.4286 |

<p align="center">
  <img src="results/plots/fig2_rrf_k_sensitivity.png" alt="RRF smoothing constant k sensitivity" width="720">
</p>

### Accuracy vs. latency (report Fig. 4)

<p align="center">
  <img src="results/plots/fig3_accuracy_vs_latency_v2.png" alt="NDCG@10 versus mean query latency" width="720">
</p>

---

## Findings and Error Analysis

### 1. Asymmetric hybrid fusion

BM25 (0.2326) trails dense BGE (0.4035) by 0.1709 absolute NDCG@10. With an equal vote, lexical false positives can push out high-precision semantic hits, and NDCG@10 falls to 0.3497. Tuning *k* alone could not fix this: NDCG@10 declines monotonically from 0.3666 (*k* = 1) to 0.3478 (*k* = 150). Calibrating α shows two regimes:

- **Top-10 precision (α = 0.95):** highest NDCG@10, with BM25 acting as a lexical tie-breaker.
- **Deep-pool recall (α = 0.60):** highest Recall@50 (0.6316), showing that lexical and semantic signals complement each other at broader depths.

### 2. Cross-encoder domain shift

Neither web-trained reranker reached W-RRF's aggregate NDCG@10. Stage 4 scored above equal-weight RRF (3b, 0.3497) but peaked at 0.3743 (K = 50); Stage 5 peaked at 0.3751 (K = 20) and fell to 0.3489 (K = 50). Two factors account for this:

1. **Domain shift** from short factual web passages (MS MARCO) to long, opinionated financial forum posts (FiQA).
2. **512-token truncation**, which cuts off the concluding advice in long answers.

Enlarging the Stage 4 pool from K = 50 to K = 100 also let in tail distractors (0.3743 → 0.3706) and nearly doubled latency. W-RRF is therefore the better default engine, sitting on the accuracy–latency Pareto frontier alongside BM25, while cross-encoders are better suited to selective routing.

### 3. Queries rescued by `bge-reranker-base` (K = 50, NDCG@10)

From `results/bge_reranker_wins.csv`:

| QID | Query | BM25 | Dense BGE | Weighted RRF | BGE Rerank |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 5125 | Regarding Australian CBS takeover of TEN | 1.0000 | 0.0000 | 0.0000 | **1.0000** |
| 5155 | For insurance, why should you refuse \$4,000/year for only 10 years and prefer \$500/year indefinitely? | 1.0000 | 0.0000 | 0.0000 | **1.0000** |
| 3830 | US citizen transferring money to Indian fiance to buy property | 0.0000 | 0.2891 | 0.3333 | **1.0000** |

These cover a rare corporate entity, a numerical comparison, and a multi-constraint cross-border question.

### 4. Stage 1–4 error taxonomy (NDCG@10)

From `results/qualitative_case_studies.csv`. "MiniLM Rerank" is Stage 4 at K = 50.

| Category | QID | Query | BM25 | BGE | Equal RRF | MiniLM Rerank |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| BM25 beats dense | 5125 | Regarding Australian CBS takeover of TEN | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| BM25 beats dense | 6849 | What do the points in a stock market index epresent? | 1.0000 | 0.0000 | 0.0000 | 0.4307 |
| Dense beats BM25 | 2551 | How to find cheaper alternatives to a traditional home telephone line? | 0.0000 | 1.0000 | 0.2977 | 1.0000 |
| Dense beats BM25 | 603 | Will one’s education loan application be rejected if one doesn't have a payslip providing collateral? | 0.0000 | 1.0000 | 0.0000 | 0.6309 |
| Rerank beats equal RRF | 10039 | Do individual investors use Google to obtain stock quotes? | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| Rerank beats equal RRF | 6800 | I don't live in America. How can I buy IPO stock of newly listed companies in the United States? | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| Hard failure | 7803 | Can the Delta be used to calculate the option premium given a certain target? | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Hard failure | 7017 | Basic Algorithmic Trading Strategy | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

The two "rerank beats equal RRF" cases recover hits that equal fusion lost; pure BGE also scores 1.0000 on both. Query text is reproduced as it appears in the dataset.

### 5. Engineering challenges from live deployment

- **API and hosting pivots:** Groq's free-tier deprecation of Llama 3.1/3.3 (404) forced a switch to `openai/gpt-oss-120b/20b`. A 402 paywall on free Hugging Face Docker Spaces moved deployment to Streamlit Community Cloud.
- **Stochastic formatting:** `gpt-oss-120b` occasionally emitted CJK brackets (U+3010/U+3011) and bracketless tags (`**Doc 407316**`), so citation handling had to tolerate several formats. Some minor non-determinism remained on adversarial inputs even at T = 0.0 with a fixed seed.
- **Context dilution:** on adversarial inputs, widening context from K = 5 to K = 10 lowered signal-to-noise and occasionally caused instruction drift, so K = 5 is the default.

---

## Web Application

`app.py` is a Streamlit + Plotly interface with three tabs.

| Tab | What it does |
| :--- | :--- |
| **Financial Q&A** | Preset or custom queries, W-RRF retrieval, grounded Groq synthesis, audit badge, inline `Doc ID` pills, latency and citation cards, and expandable evidence with cited documents highlighted |
| **Retriever Workbench** | Side-by-side top-5 for BM25, Dense BGE, Equal RRF (α = 0.50), and Weighted RRF (α = 0.95), with latencies and BM25/BGE top-5 overlap; optional local MiniLM cross-encoder rerank (K = 20) |
| **BEIR FiQA Benchmarks (648 Queries)** | Interactive architecture comparison, accuracy–latency chart, α sweep, *k* sensitivity, master table, and query-level case studies |

**Sidebar controls (apply to Financial Q&A):** dense weight α (0.00–1.00, default 0.95), context size Top-K (3–10, default 5), and synthesis model (`openai/gpt-oss-120b` or `openai/gpt-oss-20b`).

**Live testing** confirmed deterministic top-5 retrieval, `VERIFIED` audits on financial queries (emergency funds, Roth IRA), `ABSTAINED` outcomes on out-of-domain queries (2026 FIFA World Cup), and safe escaping of the XSS payload `<b>Tax</b> & <script>alert(1)</script> if 10% < 20% on $4,000/yr?`.

---

## Repository Structure

```text
FinHybridRAG-BEIR/
├── app.py                          # Streamlit + Plotly app (auto-fetches HF artifacts)
├── requirements.txt                # App runtime dependencies (fastembed ONNX; no PyTorch)
├── Dockerfile                      # python:3.11-slim image with CPU PyTorch, serves on port 7860
├── LICENSE                         # MIT License
├── .devcontainer/
│   └── devcontainer.json           # Dev container / Codespaces setup (port 8501)
├── .streamlit/
│   └── config.toml                 # Dark theme, minimal toolbar, file watcher disabled
├── src/
│   ├── 1_download_data.py          # Downloads BEIR FiQA and writes Parquet files
│   ├── bm25_retriever.py           # BM25 index build and search (bm25s)
│   ├── dense_retriever.py          # Chunked float16 NumPy dense search (fastembed, ST fallback)
│   ├── hybrid_reranker.py          # Pure-Python RRF and cross-encoder pipeline
│   ├── evaluate_retrievers.py      # Stages 1–3 benchmark, k sweep, Stage 4 candidate export
│   ├── analyze_and_plot.py         # Stage 4 evaluation (K = 20/50/100), case studies, plots
│   ├── weighted_rrf_ablation.py    # α sweep and Stage 5 candidate export
│   ├── finalize_benchmark.py       # Row 3c and Stage 5; builds the 11-system master table
│   ├── generate_ieee_plots.py      # 300-DPI report figures
│   ├── rag_generator.py            # Groq grounded generator and citation auditor
│   └── deploy_hf_space.py          # Uploads artifacts to HF Hub and sets up an HF Docker Space
└── results/
    ├── stage1_to_3_metrics.csv     # Stages 1–3 metrics
    ├── final_benchmark.csv         # Stages 1–4 metrics
    ├── master_benchmark_v2.csv     # All 11 configurations
    ├── weighted_rrf_ablation.csv   # α sweep
    ├── rrf_k_sensitivity.csv       # k sweep
    ├── qualitative_case_studies.csv  # Stage 1–4 query-level cases
    ├── bge_reranker_wins.csv       # Top 3 BGE-reranker rescues
    └── plots/
        ├── fig1_master_comparison_v2.png    # Report Fig. 2
        ├── fig2_rrf_k_sensitivity.png       # k sweep (supplementary)
        ├── fig3_accuracy_vs_latency_v2.png  # Report Fig. 4
        └── fig4_weighted_rrf_alpha.png      # Report Fig. 3
```

`data/`, `indexes/`, and `results/*.json` are generated or downloaded locally and are excluded from Git.

---

## Local Quickstart

Requires Python 3.11.

```bash
# 1. Clone the repository
git clone https://github.com/StreamlinedTachyon/FinHybridRAG-BEIR.git
cd FinHybridRAG-BEIR

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

**Groq API key (optional):** to enable answer synthesis, create a file named `.env` in the project root before launching:

```text
GROQ_API_KEY=your_groq_api_key_here
```

On Streamlit Community Cloud, add `GROQ_API_KEY` to the app secrets instead. Without a key, the app runs in retrieval-only mode.

**Index artifacts:** on first launch, if local files are missing, the app downloads them from [`theonlyeagle/finhybridrag-beir-artifacts`](https://huggingface.co/datasets/theonlyeagle/finhybridrag-beir-artifacts): `data/corpus.parquet` (27.7 MB), `indexes/bm25_index/`, `indexes/dense/embeddings_bge.npy` (44.3 MB), and `indexes/dense/dense_doc_ids.json`. Set `HF_DATASET_REPO` to use a different dataset repository. `fastembed` also downloads its ONNX query model on first use.

**Optional local cross-encoder** in the Retriever Workbench:

```bash
pip install sentence-transformers
```

**Docker (alternative):**

```bash
docker build -t finhybridrag-beir .
docker run -p 7860:7860 -e GROQ_API_KEY=your_groq_api_key_here finhybridrag-beir
# open http://localhost:7860
```

---

## Reproducing the Benchmark

The committed CSVs in `results/` hold the reported numbers. Re-running the scripts overwrites them, and latencies will vary with hardware.

**Extra dependency:** the evaluation scripts import `src/hybrid_reranker.py`, which needs `sentence-transformers` (not listed in `requirements.txt`).

**External GPU steps:** corpus encoding and cross-encoder scoring were run on a Colab T4 GPU. That Colab code and its score files are **not included in this repository**, so the dense embeddings and rerank scores must be produced separately before the dependent steps. The hosted artifacts include BGE embeddings only, not MiniLM embeddings.

Run from the repository root:

| Step | Command or action | Produces |
| :---: | :--- | :--- |
| 0 | `pip install -r requirements.txt sentence-transformers` | Environment |
| 1 | `python src/1_download_data.py` | `data/` Parquet files (corpus, queries, test queries, qrels) |
| 2 | `python src/bm25_retriever.py` | `indexes/bm25_index/` |
| 3 | *External:* encode the corpus with both bi-encoders (L2-normalized) | `indexes/dense/embeddings_bge.npy`, `embeddings_minilm.npy`, `dense_doc_ids.json` |
| 4 | `python src/evaluate_retrievers.py` | `stage1_to_3_metrics.csv`, `rrf_k_sensitivity.csv`, `rerank_candidates_top100.json` |
| 5 | *External:* score step 4 candidates with the MiniLM cross-encoder | `results/rerank_scores_top100.json` |
| 6 | `python src/analyze_and_plot.py` | `final_benchmark.csv`, `qualitative_case_studies.csv`, Stage 1–4 plots |
| 7 | `python src/weighted_rrf_ablation.py` | `weighted_rrf_ablation.csv`, α plot, `weighted_candidates_top50.json` |
| 8 | *External:* score step 7 candidates with `bge-reranker-base` | `results/bge_rerank_scores_top50.json` |
| 9 | `python src/finalize_benchmark.py` | `master_benchmark_v2.csv`, `bge_reranker_wins.csv`, updated plots |
| 10 | `python src/generate_ieee_plots.py` | Final report figures |

The score files from steps 5 and 8 must have this structure (pool keys are `"20"`, `"50"`, `"100"` for step 5 and `"20"`, `"50"` for step 8):

```json
{
  "scores": { "<query_id>": { "<doc_id>": 0.0 } },
  "mean_gpu_latency_ms": { "20": 0.0, "50": 0.0 },
  "p95_gpu_latency_ms": { "20": 0.0, "50": 0.0 }
}
```

---

## Limitations and Future Work

**Limitations**

- The citation auditor checks document-ID membership, not whether the cited text entails the claim.
- Exact O(N) NumPy scanning will need approximate indexing beyond about 10⁶ documents.
- The corpus is fixed and offline, with binary relevance labels; the app does not give personalized financial advice.

**Future work**

1. A query-adaptive reranking router that fires only when lexical–dense top-5 overlap is zero or dense confidence is low.
2. Long-context financial cross-encoder fine-tuning beyond 512 tokens.
3. An NLI claim-entailment verifier on top of the regex ID auditor.
4. HNSW / IVF-PQ approximate indexing for corpora with millions of documents.
5. A comparison with score-level convex combination, which Bruch et al. report can outperform RRF.

---

## Academic Integrity Note

In accordance with institutional guidelines, AI-assisted tools were used for implementation assistance, debugging, and LaTeX formatting. All experiments, 648-query evaluations, cloud deployments, and result verifications were executed and validated by the author, who assumes full responsibility for the submitted work.

---

## References

1. P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W. Yih, T. Rocktäschel, S. Riedel, and D. Kiela, "Retrieval-augmented generation for knowledge-intensive NLP tasks," *NeurIPS*, vol. 33, pp. 9459–9474, 2020.
2. S. Robertson and H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," *Foundations and Trends in Information Retrieval*, vol. 3, no. 4, pp. 333–389, 2009.
3. X. H. Lù, "BM25S: Orders of magnitude faster lexical search via eager sparse scoring," *arXiv:2407.03618*, 2024.
4. N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," *EMNLP-IJCNLP*, pp. 3982–3992, 2019.
5. W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou, "MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers," *NeurIPS*, vol. 33, pp. 5776–5788, 2020.
6. S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, D. Lian, and J.-Y. Nie, "C-Pack: Packed resources for general Chinese embeddings," *SIGIR*, 2024.
7. S. Bruch, S. Gai, and A. Ingber, "An analysis of fusion functions for hybrid retrieval," *ACM Transactions on Information Systems*, vol. 42, no. 1, pp. 1–35, 2024.
8. G. V. Cormack, C. L. A. Clarke, and S. Buettcher, "Reciprocal rank fusion outperforms Condorcet and individual rank learning methods," *SIGIR*, pp. 758–759, 2009.
9. R. Nogueira and K. Cho, "Passage re-ranking with BERT," *arXiv:1901.04085*, 2019.
10. T. Nguyen, M. Rosenberg, X. Song, J. Gao, S. Tiwary, R. Majumder, and L. Deng, "MS MARCO: A human generated machine reading comprehension dataset," *CoCo @ NIPS*, 2016.
11. OpenAI, "gpt-oss-120b & gpt-oss-20b model card," *arXiv:2508.10925*, 2025.
12. M. Maia, S. Handschuh, A. Freitas, B. Davis, R. McDermott, M. Zarrouk, and A. Balahur, "WWW'18 open challenge: Financial opinion mining and question answering," *Companion Proc. WWW*, pp. 1941–1942, 2018.
13. N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, and I. Gurevych, "BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models," *NeurIPS Datasets and Benchmarks Track*, 2021.
14. K. Järvelin and J. Kekäläinen, "Cumulated gain-based evaluation of IR techniques," *ACM Transactions on Information Systems*, vol. 20, no. 4, pp. 422–446, 2002.

---

## License

Released under the [MIT License](LICENSE). © 2026 Divyata Rajput.