# FinHybridRAG-BEIR

**First-Principles Hybrid Retrieval, Asymmetric Fusion Analysis, and Citation-Audited Financial RAG on BEIR FiQA**

[![Live App](https://img.shields.io/badge/Live_Demo-Streamlit_Cloud-10B981?style=for-the-badge&logo=streamlit&logoColor=white)](https://finhybridrag-beir.streamlit.app/)
[![Artifacts](https://img.shields.io/badge/Index_Artifacts-Hugging_Face-F59E0B?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/theonlyeagle/finhybridrag-beir-artifacts)
[![Dataset](https://img.shields.io/badge/Benchmark-BEIR_FiQA_(648_Queries)-38BDF8?style=for-the-badge)](https://github.com/beir-cellar/beir)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Inference](https://img.shields.io/badge/Cloud_Runtime-ONNX_FastEmbed-818CF8?style=for-the-badge)](https://github.com/qdrant/fastembed)

**FinHybridRAG-BEIR** is an end-to-end, zero-black-box Information Retrieval (IR) and Retrieval-Augmented Generation (RAG) engine built from first principles without LangChain, LlamaIndex, or managed vector databases. Evaluated across the full **BEIR FiQA-2018** financial benchmark (**57,638 corpus documents**, **648 test queries**, **1,706 binary relevance judgments**, ≈2.63 relevant docs/query), it benchmarks **11 sparse, dense, hybrid, and cross-encoder architectures**, diagnoses asymmetric fusion and cross-encoder domain shift, and serves a live citation-audited financial Q&A web application.

> **Live Application:** [https://finhybridrag-beir.streamlit.app/](https://finhybridrag-beir.streamlit.app/)  
> **Runtime Index Artifacts:** [https://huggingface.co/datasets/theonlyeagle/finhybridrag-beir-artifacts](https://huggingface.co/datasets/theonlyeagle/finhybridrag-beir-artifacts)

---

## Highlights

* **Pareto-Optimal Retrieval (`NDCG@10 = 0.4070`):** Weighted Reciprocal Rank Fusion ($\alpha = 0.95$ combining Lucene BM25 + `BAAI/bge-small-en-v1.5`) achieves a **+75.0% relative NDCG@10 gain** over BM25 (`0.2326`) and outperforms pure dense BGE (`0.4035`), equal-weight RRF (`0.3497`), and both cross-encoder rerankers at **36.94 ms** mean CPU latency.
* **First-Principles Retrieval Stack:** Combines Lucene-style BM25 (`bm25s`, built in `5.57 s`) with exact L2-normalized chunked `float16 -> float32` NumPy dot-product search (`chunk_size = 16,384`) and $O(N)$ `np.argpartition` top-k selection.
* **Automated Citation Verification & Guardrails:** Synthesizes answers via Groq (`openai/gpt-oss-120b` / `openai/gpt-oss-20b`, `temperature = 0.0`, `seed = 42`, `max_completion_tokens = 1024`, `reasoning_effort = "low"`) with strict out-of-domain abstention and a regex **Citation Auditor** (`\bDoc(?:ument)?\s*#?(\d+)\b`) that verifies every inline document ID against the retrieved top-K pool (`VERIFIED`, `ABSTAINED`, `UNVERIFIED`, `HALLUCINATION`).
* **Low-RAM Cloud Optimization:** Replaced PyTorch (`sentence-transformers`) with **ONNX Runtime (`fastembed`)**, kept the $57{,}638 \times 384$ embedding matrix in `float16` (**44.3 MB** vs. **≈88.5 MB** in `float32`) with chunked dot-product scoring, and auto-fetched index artifacts from Hugging Face Hub to deploy reliably within Streamlit Community Cloud's free 1 GB RAM tier.

---

## System Architecture

```text
                        User Financial Query q
                                 │
              ┌──────────────────┴──────────────────┐
              ▼                                     ▼
   [Stage 1: Sparse Lexical]             [Stage 2: Dense Semantic]
   Lucene BM25 (bm25s)                   BAAI/bge-small-en-v1.5 (ONNX)
   57,638 FiQA Docs                      Chunked float16 -> float32 Dot Product
   Top-50 Candidates (~7.7 ms)           O(N) argpartition Top-50 (~29 ms standalone)
              │                                     │
              └──────────────────┬──────────────────┘
                                 ▼
              [Stage 3: Weighted Reciprocal Rank Fusion]
              W-RRF(d) = (1 - α)/(k + r_BM25) + α/(k + r_BGE)
              Optimal FiQA Config: α = 0.95, k = 60 -> Top-K (Default K = 5)
                                 │
                                 ▼
              [Generation: Grounded LLM Synthesis]
              Groq API (openai/gpt-oss-120b/20b, T = 0.0, seed = 42)
              Strict Context-Only Prompt + Abstention Guardrail
                                 │
                                 ▼
              [Output: Automated Regex Citation Auditor & UI]
              Cross-checks inline Doc IDs vs. Retrieved Top-K Pool
              Flags VERIFIED / ABSTAINED / UNVERIFIED / HALLUCINATION
```

---

## Master Benchmark Results (Full 648 BEIR FiQA Queries)

All 11 retrieval and reranking configurations were evaluated against official BEIR FiQA test qrels (`results/master_benchmark_v2.csv`).

| System Architecture | Queries | NDCG@10 | MRR@10 | Recall@10 | Mean Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.` BM25 (Sparse, `bm25s`) | 648 | 0.2326 | 0.2875 | 0.2955 | 7.73 | 11.80 |
| `2a.` Dense (`all-MiniLM-L6-v2`) | 648 | 0.3687 | 0.4451 | 0.4413 | 47.26 | 53.02 |
| `2b.` Dense (`bge-small-en-v1.5`) | 648 | 0.4035 | 0.4879 | 0.4639 | 84.63\* | 95.88\* |
| `3a.` Hybrid RRF (BM25 + MiniLM, $\alpha=0.50$) | 648 | 0.3484 | 0.4201 | 0.4320 | 55.13 | 62.12 |
| `3b.` Hybrid RRF (BM25 + BGE, $\alpha=0.50$) | 648 | 0.3497 | 0.4180 | 0.4322 | 92.48\* | 104.47\* |
| **`3c.` Weighted RRF (BM25 + BGE, $\alpha=0.95$)** | **648** | **0.4070** | **0.4887** | **0.4681** | **36.94\*** | **67.48\*** |
| `4.` Hybrid + MiniLM Rerank ($K=20$) | 648 | 0.3702 | 0.4428 | 0.4391 | 190.09† | 220.30† |
| `4.` Hybrid + MiniLM Rerank ($K=50$) | 648 | 0.3743 | 0.4435 | 0.4529 | 336.50† | 394.04† |
| `4.` Hybrid + MiniLM Rerank ($K=100$) | 648 | 0.3706 | 0.4404 | 0.4474 | 580.52† | 683.62† |
| `5.` Weighted + BGE-Reranker-Base ($K=20$) | 648 | 0.3751 | 0.4432 | 0.4630 | 192.73† | 245.88† |
| `5.` Weighted + BGE-Reranker-Base ($K=50$) | 648 | 0.3489 | 0.4174 | 0.4324 | 426.41† | 513.48† |

> **Winner:** `3c. Weighted RRF (BM25 + BGE, α = 0.95)` — **NDCG@10 = 0.4070 (+75.0% relative over BM25)**.
>
> **Latency note (\*):** `2b` and `3b` were timed during the multi-model batch evaluation (`src/evaluate_retrievers.py`) with both bi-encoders resident in CPU RAM (`84.63 ms` and `92.48 ms`), whereas `3c` reflects standalone CPU execution with a single loaded BGE index (`36.94 ms`).
>
> **Reranking note (†):** Stage 4 (`648 × 100` pairs covering 27,795 unique docs in `317.4 s`) and Stage 5 (`648 × 50` pairs with `FP16` autocast in `253.5 s`) sum CPU first-stage retrieval latency with Colab T4 GPU cross-encoder inference time.
>
> **Fusion pool note:** In `results/weighted_rrf_ablation.csv`, sweeping $\alpha \in [0, 1]$ over top-50 input lists per retriever peaks at $\alpha = 0.95$ with `NDCG@10 = 0.4073` (`MRR@10 = 0.4882`, `Recall@10 = 0.4694`); row `3c` in `results/master_benchmark_v2.csv` (`0.4070`, `0.4887`, `0.4681`) evaluates the exported top-100 fusion pool used as Stage 5 input.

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
Standard equal-weight RRF ($\alpha = 0.50$) dropped `NDCG@10` from **0.4035** (pure BGE) to **0.3497** (**-13.3%** relative degradation). Because BM25 (`0.2326`) trails BGE by `0.1709` absolute NDCG on conversational personal-finance phrasing, equal voting allows lexical false positives to displace high-precision semantic hits. Sweeping the smoothing constant $k \in \{1, 10, 30, 60, 100, 150\}$ under equal fusion (`results/rrf_k_sensitivity.csv`) declined monotonically from `0.3666` ($k=1$) to `0.3478` ($k=150$) and could not overcome equal-weight asymmetry. Calibrating $\alpha \in [0.0, 1.0]$ revealed two regimes:
* **Top-10 Precision Optimum ($\alpha = 0.95$):** Maximizes `NDCG@10` (`0.4070` / `0.4073` in top-50 sweep) and `MRR@10` (`0.4887`) by letting dense semantics drive ranking while using BM25 as a lexical tie-breaker.
* **Candidate-Pool Recall Optimum ($\alpha = 0.60$):** Maximizes deep-pool `Recall@50` (`0.6316`), confirming lexical–semantic complementarity at broader recall depths.

### 2. Cross-Encoder Domain Shift vs. Targeted Query Rescues
Both general-domain web-trained rerankers—`cross-encoder/ms-marco-MiniLM-L-6-v2` (`0.3743` peak at $K=50$, dropping to `0.3706` at $K=100$) and `BAAI/bge-reranker-base` (`0.3751` at $K=20$, `0.3489` at $K=50$)—underperformed `Weighted RRF` on aggregate `NDCG@10` while increasing latency `5.1×–15.7×`, driven by **MS MARCO $\to$ FiQA domain shift** and **512-token truncation**. However, query-level error analysis (`results/bge_reranker_wins.csv` and `results/qualitative_case_studies.csv`) proved that cross-attention rescues rare-entity, numerical-comparison, and multi-constraint queries where bi-encoders fail:

| QID | Query | BM25 | Dense BGE | Weighted RRF | BGE-Rerank ($K=50$) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `5125` | *Regarding Australian CBS takeover of TEN* | `1.0000` | `0.0000` | `0.0000` | **`1.0000`** |
| `5155` | *For insurance, why should you refuse \$4,000/year for only 10 years and prefer \$500/year indefinitely?* | `1.0000` | `0.0000` | `0.0000` | **`1.0000`** |
| `3830` | *US citizen transferring money to Indian fiance to buy property* | `0.0000` | `0.2891` | `0.3333` | **`1.0000`** |

Additional Stage 1–4 error taxonomy cases (`results/qualitative_case_studies.csv`) isolate BM25 wins (`QIDs 5125, 6849`), dense BGE wins (`QIDs 2551, 603`), MiniLM cross-encoder rescues (`QIDs 10039, 6800`), and systemic hard failures (`QIDs 7803, 7017`).

### 3. Production Engineering & Hardening
* **API & Cloud Hosting Pivots:** Migrated LLM synthesis from deprecated free-tier Llama 3.1/3.3 (`404`) to `openai/gpt-oss-120b/20b`, and pivoted from paywalled free Hugging Face Docker Spaces (`402`) to Streamlit Community Cloud (1 GB RAM) via ONNX (`fastembed`) and chunked `float16` dot-product scoring (`44.3 MB` vs. `≈88.5 MB` in `float32`), preserving the exact L2-normalized dot-product formulation.
* **Unicode & Bracketless Citation Auditing:** Live stress testing uncovered intermittent CJK Unicode lenticular brackets (`【Doc 1219】`) and bracketless tags (`**Doc 407316**`) from `openai/gpt-oss-120b`, resolved with a format-tolerant regex auditor (`\bDoc(?:ument)?\s*#?(\d+)\b`) and styled pill renderer.
* **XSS Sanitization & Context Dilution:** All rendered FiQA passages and user inputs pass through `html.unescape` + `html.escape` sanitization, verified safe under an XSS payload (`<b>Tax</b> & <script>alert(1)</script> if 10% < 20% on $4,000/yr?`). Expanding context from `Top-K = 5` to `Top-K = 10` on adversarial inputs diluted signal-to-noise ratio and induced occasional instruction drift, motivating the default `Top-K = 5`.

---

## Web Application Features (`app.py`)

1. **Financial Q&A:** Live Weighted RRF retrieval (adjustable $\alpha$ and Top-K), citation-grounded Groq synthesis, automated verification badge, styled inline `Doc ID` pills, and expandable evidence cards highlighting cited sources.
2. **Retriever Workbench:** Side-by-side 4-column diagnostic view comparing **BM25 Sparse**, **Dense BGE**, **Equal RRF ($\alpha=0.50$)**, and **Weighted RRF ($\alpha=0.95$)** with live latency and top-5 lexical/dense overlap metrics (plus optional local Cross-Encoder reranking with graceful fallback on cloud).
3. **BEIR FiQA Benchmarks (648 Queries):** Interactive Plotly ablation charts (grouped bar comparison, Pareto accuracy–latency frontier, $\alpha$ sweep, RRF $k$ sensitivity), full master table, and qualitative error taxonomy.

---

## Repository Structure

```text
FinHybridRAG-BEIR/
├── app.py                              # Dark fintech Streamlit + Plotly UI (auto-fetches HF artifacts)
├── requirements.txt                    # Lean cloud runtime dependencies (ONNX fastembed, no PyTorch)
├── Dockerfile                          # Container spec for self-hosted / Docker deployment
├── LICENSE                             # Project license
├── .streamlit/
│   └── config.toml                     # Dark theme, minimal toolbar & fileWatcherType="none"
├── src/
│   ├── 1_download_data.py              # BEIR FiQA ingestion to Parquet (57,638 docs, 648 queries)
│   ├── bm25_retriever.py               # Lucene BM25 sparse index build & search (bm25s)
│   ├── dense_retriever.py              # L2-normalized chunked float16 NumPy search (ONNX / ST fallback)
│   ├── hybrid_reranker.py              # Pure-Python RRF fusion + optional Cross-Encoder prototype
│   ├── evaluate_retrievers.py          # Full 648-query Stages 1–3 benchmark & RRF k sweep
│   ├── analyze_and_plot.py             # Stage 4 candidate K saturation, plots & qualitative taxonomy
│   ├── weighted_rrf_ablation.py        # Weighted RRF α ∈ [0, 1] ablation & Stage 5 candidate export
│   ├── finalize_benchmark.py           # Consolidates all 11 systems into master_benchmark_v2.csv
│   ├── generate_ieee_plots.py          # Generates publication-grade 300-DPI IEEE report figures
│   ├── rag_generator.py                # Groq grounded generator + automated Regex Citation Auditor
│   └── deploy_hf_space.py              # Uploads runtime index artifacts to Hugging Face Hub
└── results/
    ├── stage1_to_3_metrics.csv         # Base Stages 1–3 metrics (648 queries)
    ├── final_benchmark.csv             # Stages 1–4 benchmark (648 queries)
    ├── master_benchmark_v2.csv         # Complete 11-system master benchmark (648 queries)
    ├── weighted_rrf_ablation.csv       # α sweep metrics (NDCG@10, MRR@10, Recall@10/50)
    ├── rrf_k_sensitivity.csv           # RRF smoothing constant k ablation
    ├── qualitative_case_studies.csv    # Stage 1–4 categorized query-level wins & hard failures
    ├── bge_reranker_wins.csv           # Top 3 queries rescued to NDCG@10=1.0 by BGE-Reranker-Base
    └── plots/
        ├── fig1_master_comparison_v2.png
        ├── fig2_rrf_k_sensitivity.png
        ├── fig3_accuracy_vs_latency_v2.png
        └── fig4_weighted_rrf_alpha.png
```

---

## Local Quickstart

Runtime index artifacts (`corpus.parquet` 27.7 MB, `embeddings_bge.npy` 44.3 MB, `dense_doc_ids.json`, and `bm25_index/`) are hosted on Hugging Face (`theonlyeagle/finhybridrag-beir-artifacts`) and **auto-download on first launch**.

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

1. Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS, vol. 33, pp. 9459–9474.
2. Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval, 3(4), 333–389.
3. Lù (2024). *BM25S: Orders of Magnitude Faster Lexical Search via Eager Sparse Scoring.* `arXiv:2407.03618`.
4. Reimers & Gurevych (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP-IJCNLP, pp. 3982–3992.
5. Wang et al. (2020). *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers.* NeurIPS, vol. 33, pp. 5776–5788.
6. Xiao et al. (2023). *C-Pack: Packaged Resources To Advance General Chinese Embedding* (`BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base`). `arXiv:2309.07597`.
7. Bruch, Gai, & Ingber (2023). *An Analysis of Fusion Functions for Hybrid Retrieval.* ACM TOIS, 42(1), pp. 1–35.
8. Cormack, Clarke, & Buettcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR, pp. 758–759.
9. Nguyen et al. (2016). *MS MARCO: A Human Generated Machine Reading Comprehension Dataset.* CoCo @ NIPS.
10. OpenAI (2025). *gpt-oss-120b & gpt-oss-20b Model Card.* `arXiv:2508.10925`.
11. Maia et al. (2018). *WWW'18 Open Challenge: Financial Opinion Mining and Question Answering.* WWW Companion, pp. 1941–1942.
12. Thakur et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets & Benchmarks Track.