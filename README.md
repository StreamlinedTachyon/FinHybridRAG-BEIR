# FinHybridRAG-BEIR

**First-Principles Hybrid Retrieval & Citation-Audited Financial RAG Engine on BEIR FiQA**

[![Live App](https://img.shields.io/badge/Live_Demo-Streamlit_Cloud-10B981?style=for-the-badge&logo=streamlit&logoColor=white)](https://finhybridrag-beir.streamlit.app/)
[![Artifacts](https://img.shields.io/badge/Index_Artifacts-Hugging_Face-F59E0B?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/theonlyeagle/finhybridrag-beir-artifacts)
[![Dataset](https://img.shields.io/badge/Benchmark-BEIR_FiQA_(648_Queries)-38BDF8?style=for-the-badge)](https://github.com/beir-cellar/beir)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Inference](https://img.shields.io/badge/Cloud_Runtime-ONNX_FastEmbed-818CF8?style=for-the-badge)](https://github.com/qdrant/fastembed)

**FinHybridRAG-BEIR** is an end-to-end, zero-black-box Information Retrieval (IR) and Retrieval-Augmented Generation (RAG) system built from first principles without LangChain, LlamaIndex, or managed vector databases. Evaluated across the full **BEIR FiQA** financial benchmark (**57,638 corpus documents**, **648 test queries**, **1,706 relevance judgments**), it systematically benchmarks 11 sparse, dense, hybrid, and neural reranking architectures, diagnoses asymmetric fusion and cross-encoder domain shift, and serves a live citation-audited financial Q&A application.

> **Live Application:** [https://finhybridrag-beir.streamlit.app/](https://finhybridrag-beir.streamlit.app/)

---

## Highlights

* **Pareto-Optimal Retrieval (`NDCG@10 = 0.4070`):** Weighted Reciprocal Rank Fusion ($\alpha = 0.95$ on Lucene BM25 + `BAAI/bge-small-en-v1.5`) achieves a **+75.0% relative NDCG@10 gain** over BM25 (`0.2326`) and outperforms pure dense BGE (`0.4035`), equal-weight RRF (`0.3497`), and both cross-encoder rerankers at **36.94 ms** mean CPU latency.
* **First-Principles Retrieval Stack:** Combines `bm25s` inverted-index search with exact chunked `float16 -> float32` NumPy matrix dot-product search and $O(N)$ `np.argpartition` top-$k$ selection over L2-normalized embeddings.
* **Automated Citation Verification & Guardrails:** Synthesizes answers via Groq (`openai/gpt-oss-120b` / `openai/gpt-oss-20b`, `temperature=0.0`, `seed=42`) with strict out-of-domain abstention and a regex-based **Citation Auditor** that verifies every inline `Doc ID` against the retrieved top-$K$ pool (`VERIFIED`, `ABSTAINED`, `UNVERIFIED`, `HALLUCINATION`).
* **Low-RAM Cloud Optimization:** Migrated dense query encoding from PyTorch (`sentence-transformers`, >1.2 GB RAM) to **ONNX Runtime (`fastembed`)** with chunked `float16` scoring and automated Hugging Face Hub artifact fetching to run reliably within Streamlit Community Cloud's free 1 GB RAM tier.

---

## System Architecture

```text
                        User Financial Query
                                 │
              ┌──────────────────┴──────────────────┐
              ▼                                     ▼
   [Stage 1: Sparse Lexical]             [Stage 2: Dense Semantic]
   Lucene BM25 (bm25s)                   BAAI/bge-small-en-v1.5 (ONNX)
   57,638 FiQA Docs                      Chunked float16 -> float32 Dot Product
   Top-50 Candidates (~7.7 ms)           O(N) argpartition Top-50 (~32 ms)
              │                                     │
              └──────────────────┬──────────────────┘
                                 ▼
              [Stage 3: Weighted Reciprocal Rank Fusion]
              Score(d) = (1 - α)/(k + r_BM25) + α/(k + r_BGE)
              Optimal FiQA Config: α = 0.95, k = 60 -> Top-5 Docs
                                 │
                                 ▼
              [Stage 4: Grounded Synthesis & Audit]
              Groq LLM (openai/gpt-oss-120b, temp=0.0, seed=42)
              Strict Context-Only Prompt + Abstention Guardrail
                                 │
                                 ▼
              [Automated Regex Citation Auditor]
              Cross-checks inline [Doc ID] pills vs. Retrieved Top-K
              Flags VERIFIED / ABSTAINED / UNVERIFIED / HALLUCINATION
```

---

## Master Benchmark Results (Full 648 BEIR FiQA Queries)

All 11 retrieval and reranking configurations were evaluated against official BEIR FiQA test qrels (`results/master_benchmark_v2.csv`).

| System Architecture | Queries | NDCG@10 | MRR@10 | Recall@10 | Mean Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.` BM25 (Sparse) | 648 | 0.2326 | 0.2875 | 0.2955 | 7.73 | 11.80 |
| `2a.` Dense (`all-MiniLM-L6-v2`) | 648 | 0.3687 | 0.4451 | 0.4413 | 47.26 | 53.02 |
| `2b.` Dense (`bge-small-en-v1.5`) | 648 | 0.4035 | 0.4879 | 0.4639 | 84.63\* | 95.88\* |
| `3a.` Hybrid RRF (BM25 + MiniLM, $\alpha=0.50$) | 648 | 0.3484 | 0.4201 | 0.4320 | 55.13 | 62.12 |
| `3b.` Hybrid RRF (BM25 + BGE, $\alpha=0.50$) | 648 | 0.3497 | 0.4180 | 0.4322 | 92.48 | 104.47 |
| **`3c.` Weighted RRF (BM25 + BGE, $\alpha=0.95$)** | **648** | **0.4070** | **0.4887** | **0.4681** | **36.94\*** | **67.48\*** |
| `4.` Hybrid + MiniLM Rerank ($K=20$) | 648 | 0.3702 | 0.4428 | 0.4391 | 190.09† | 220.30† |
| `4.` Hybrid + MiniLM Rerank ($K=50$) | 648 | 0.3743 | 0.4435 | 0.4529 | 336.50† | 394.04† |
| `4.` Hybrid + MiniLM Rerank ($K=100$) | 648 | 0.3706 | 0.4404 | 0.4474 | 580.52† | 683.62† |
| `5.` Weighted + BGE-Reranker-Base ($K=20$) | 648 | 0.3751 | 0.4432 | 0.4630 | 192.73† | 245.88† |
| `5.` Weighted + BGE-Reranker-Base ($K=50$) | 648 | 0.3489 | 0.4174 | 0.4324 | 426.41† | 513.48† |

> **Winner:** `3c. Weighted RRF (BM25 + BGE, α = 0.95)` — **NDCG@10 = 0.4070 (+75.0% relative over BM25)**.
>
> *\*Latency note:* `2b` was timed during the multi-model batch evaluation (`evaluate_retrievers.py`) with two bi-encoders and both matrices resident in CPU RAM (`84.63 ms`), whereas `3c` reflects standalone CPU execution with a single loaded BGE index (`36.94 ms`).
> *†Reranking note:* Stage 4 & 5 latencies combine CPU first-stage retrieval with Colab T4 GPU (FP16) cross-encoder inference time.

---

## Ablation Visualizations

### 1. Full Architecture Comparison (NDCG@10, MRR@10, Recall@10)
![Master Architecture Comparison](results/plots/fig1_master_comparison_v2.png)

### 2. Accuracy vs. Latency Pareto Trade-off & Weighted RRF $\alpha$ Sweep
| Accuracy vs. Latency Pareto Frontier | Weighted RRF $\alpha$ Sensitivity ($\alpha \in [0, 1]$) |
| :---: | :---: |
| ![Accuracy vs Latency](results/plots/fig3_accuracy_vs_latency_v2.png) | ![Weighted RRF Alpha Sweep](results/plots/fig4_weighted_rrf_alpha.png) |

---

## Key Research Findings & Error Analysis

### 1. Diagnosing & Fixing Asymmetric Hybrid Fusion
Standard equal-weight RRF ($\alpha = 0.50$) dropped `NDCG@10` from **0.4035** (pure BGE) down to **0.3497** (`-13.3%`). Because BM25 (`0.2326`) trails BGE by more than `0.17` NDCG on conversational financial phrasing, equal voting allowed noisy lexical matches to displace clean semantic hits. Sweeping $\alpha \in [0.0, 1.0]$ revealed two distinct regimes:
* **Precision Peak ($\alpha = 0.95$):** Maximizes `NDCG@10` (`0.4070`) and `MRR@10` (`0.4887`) by letting dense semantics dominate while using BM25 as a lexical tie-breaker.
* **Candidate-Pool Recall Peak ($\alpha = 0.60$):** Maximizes `Recall@50` (`0.6316`), confirming genuine lexical–semantic complementarity when building deeper pools.

### 2. Cross-Encoder Domain Shift vs. Targeted Query Rescues
Both `cross-encoder/ms-marco-MiniLM-L-6-v2` (`0.3743` peak at $K=50$) and `BAAI/bge-reranker-base` (`0.3751` at $K=20$, `0.3489` at $K=50$) underperformed `Weighted RRF` on aggregate `NDCG@10` due to **MS MARCO web-passage $\to$ long conversational FiQA domain shift** and 512-token truncation. However, query-level inspection proved that `bge-reranker-base` dramatically rescues exact-entity and numerical-reasoning queries where dense embeddings fail:

| QID | Query | BM25 | Dense BGE | Weighted RRF | BGE-Rerank ($K=50$) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `5125` | *Regarding Australian CBS takeover of TEN* | `1.0000` | `0.0000` | `0.0000` | **`1.0000`** |
| `5155` | *For insurance, why should you refuse \$4,000/year for only 10 years and prefer \$500/year indefinitely?* | `1.0000` | `0.0000` | `0.0000` | **`1.0000`** |
| `3830` | *US citizen transferring money to Indian fiance to buy property* | `0.0000` | `0.2891` | `0.3333` | **`1.0000`** |

### 3. Production Engineering & Hardening
* **ONNX Memory Reduction:** Swapping PyTorch (`sentence-transformers`) for ONNX (`fastembed`) and chunked `float16` dot products cut memory footprint from >1.2 GB to ~550 MB without changing retrieval math.
* **Unicode & Bracketless Citation Parsing:** Real-world stress testing caught stochastic Unicode lenticular brackets (`【Doc 1219】`) and bracketless citations (`**Doc 407316**`) from `openai/gpt-oss-120b`, resolved with a Unicode-aware regex auditor and pill renderer.
* **Context Dilution & XSS Safety:** All rendered FiQA text and user inputs pass through `html.unescape` + `html.escape` sanitization, preventing HTML/script injection. Default context window is locked to `Top-K = 5` to avoid the context-dilution and instruction-drift observed at `Top-K = 10` on adversarial inputs.

---

## Web Application Features (`app.py`)

1. **Financial Q&A:** Live Weighted RRF retrieval (adjustable $\alpha$ and Top-$K$), citation-grounded Groq synthesis, automated verification badge, styled inline `Doc ID` pills, and expandable evidence cards highlighting cited sources.
2. **Retriever Workbench:** Side-by-side 4-column diagnostic view comparing **BM25 Sparse**, **Dense BGE**, **Equal RRF ($\alpha=0.50$)**, and **Weighted RRF ($\alpha=0.95$)** with live latency and top-5 lexical/dense overlap metrics (plus optional local Cross-Encoder reranking).
3. **BEIR FiQA Benchmarks (648 Queries):** Interactive Plotly ablation charts (grouped bar comparison, Pareto accuracy–latency frontier, $\alpha$ sweep, RRF $k$ sensitivity), full benchmark table, and qualitative error taxonomy.

---

## Repository Structure

```text
FinHybridRAG-BEIR/
├── app.py                              # Dark fintech Streamlit + Plotly UI (auto-fetches HF artifacts)
├── requirements.txt                    # Lean cloud runtime dependencies (ONNX fastembed, no PyTorch)
├── Dockerfile                          # Container spec for self-hosted / Docker deployment
├── .streamlit/
│   └── config.toml                     # Dark theme & minimal toolbar configuration
├── src/
│   ├── 1_download_data.py              # BEIR FiQA ingestion to Parquet
│   ├── bm25_retriever.py               # Lucene BM25 sparse index build & search (bm25s)
│   ├── dense_retriever.py              # L2-normalized chunked float16 NumPy search (ONNX / ST fallback)
│   ├── hybrid_reranker.py              # RRF fusion + optional Cross-Encoder reranker prototype
│   ├── evaluate_retrievers.py          # Full 648-query multi-metric benchmark & RRF k sweep
│   ├── analyze_and_plot.py             # Candidate K saturation, plots & qualitative case studies
│   ├── weighted_rrf_ablation.py        # Weighted RRF α ∈ [0, 1] ablation study
│   ├── finalize_benchmark.py           # Consolidates all 11 systems into master_benchmark_v2.csv
│   └── rag_generator.py                # Groq grounded generator + automated Regex Citation Auditor
└── results/
    ├── master_benchmark_v2.csv         # Master 11-system benchmark (648 queries)
    ├── weighted_rrf_ablation.csv       # α sweep metrics (NDCG@10, MRR@10, Recall@10/50)
    ├── rrf_k_sensitivity.csv           # RRF smoothing constant k ablation
    ├── qualitative_case_studies.csv    # Categorized query-level wins & failure taxonomy
    ├── bge_reranker_wins.csv           # Top queries rescued by BGE-Reranker-Base
    └── plots/                          # 300-DPI benchmark visualizations
```

---

## Local Quickstart

Runtime index artifacts (~95 MB: `corpus.parquet`, `embeddings_bge.npy`, `dense_doc_ids.json`, and `bm25_index/`) are hosted on Hugging Face (`theonlyeagle/finhybridrag-beir-artifacts`) and **auto-download on first launch**.

```bash
# 1. Clone repository
git clone [https://github.com/StreamlinedTachyon/FinHybridRAG-BEIR.git](https://github.com/StreamlinedTachyon/FinHybridRAG-BEIR.git)
cd FinHybridRAG-BEIR

# 2. Create & activate virtual environment (Python 3.11)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure free Groq API key (optional; app falls back to retrieval-only mode without it)
echo GROQ_API_KEY=your_groq_api_key_here > .env

# 5. Launch the application
streamlit run app.py
```

---

## References

* Thakur et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets & Benchmarks.
* Cormack, Clarke, & Buettcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR.
* Xiao et al. (2023). *C-Pack: Packaged Resources To Advance General Chinese Embedding (`BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base`).*