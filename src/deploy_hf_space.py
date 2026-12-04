import os
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi

load_dotenv()

SPACE_NAME = "FinHybridRAG-BEIR"
DATASET_NAME = "finhybridrag-beir-artifacts"

SPACE_README = """---
title: FinHybridRAG-BEIR
emoji: 📊
colorFrom: emerald
colorTo: slate
sdk: docker
app_port: 7860
pinned: false
---

# FinHybridRAG-BEIR
First-principles Hybrid Retrieval (Lucene BM25 + L2-normalized NumPy Dense Search + Weighted RRF α=0.95) and Citation-Audited Financial Q&A evaluated across 648 BEIR FiQA queries.
"""


def main():
    hf_token = os.getenv("HF_TOKEN", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if not hf_token:
        raise ValueError("HF_TOKEN missing in .env! Add HF_TOKEN=hf_... first.")

    api = HfApi(token=hf_token)
    username = api.whoami()["name"]
    dataset_repo = f"{username}/{DATASET_NAME}"
    space_repo = f"{username}/{SPACE_NAME}"

    print(f"Authenticated as Hugging Face user: {username}")

    # 1. Create public HF Dataset repo and upload runtime index artifacts (~95 MB total)
    print(f"\n[1/4] Creating/updating artifact dataset repo: {dataset_repo}")
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", exist_ok=True)

    single_files = [
        ("data/corpus.parquet", "data/corpus.parquet"),
        ("indexes/dense/embeddings_bge.npy", "indexes/dense/embeddings_bge.npy"),
        ("indexes/dense/dense_doc_ids.json", "indexes/dense/dense_doc_ids.json"),
    ]
    for local_path, repo_path in single_files:
        if not Path(local_path).exists():
            raise FileNotFoundError(f"Missing required artifact: {local_path}")
        print(f"  Uploading {local_path}...")
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=repo_path,
            repo_id=dataset_repo,
            repo_type="dataset",
        )

    print("  Uploading indexes/bm25_index/...")
    api.upload_folder(
        folder_path="indexes/bm25_index",
        path_in_repo="indexes/bm25_index",
        repo_id=dataset_repo,
        repo_type="dataset",
    )

    # 2. Create Docker Space
    print(f"\n[2/4] Creating/updating Docker Space: {space_repo}")
    api.create_repo(
        repo_id=space_repo,
        repo_type="space",
        space_sdk="docker",
        exist_ok=True,
    )

    # 3. Configure Space variable & encrypted secret automatically
    print("[3/4] Setting Space environment variable (HF_DATASET_REPO) and secret (GROQ_API_KEY)...")
    api.add_space_variable(repo_id=space_repo, key="HF_DATASET_REPO", value=dataset_repo)
    if groq_key:
        api.add_space_secret(repo_id=space_repo, key="GROQ_API_KEY", value=groq_key)
    else:
        print("  Warning: GROQ_API_KEY not found in .env — app will run in retrieval-only mode until added.")

    # 4. Upload clean app code (strictly allow-listed; .env, venv, data, indexes are NEVER uploaded)
    print("[4/4] Uploading application code & Dockerfile to Space...")
    api.upload_file(
        path_or_fileobj=SPACE_README.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=space_repo,
        repo_type="space",
    )
    api.upload_folder(
        folder_path=".",
        repo_id=space_repo,
        repo_type="space",
        allow_patterns=[
            "Dockerfile",
            "requirements.txt",
            "app.py",
            ".streamlit/config.toml",
            "src/*.py",
            "results/*.csv",
            "results/plots/*.png",
        ],
    )

    print("\n" + "=" * 65)
    print("DEPLOYMENT TRIGGERED SUCCESSFULLY!")
    print(f"Live App URL : https://huggingface.co/spaces/{space_repo}")
    print(f"Artifacts    : https://huggingface.co/datasets/{dataset_repo}")
    print("Note: First Docker build takes ~3-5 minutes. Watch the 'Logs' tab on HF Spaces.")
    print("=" * 65)


if __name__ == "__main__":
    main()