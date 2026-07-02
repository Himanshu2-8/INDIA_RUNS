# Redrob AI Candidate Ranking Engine

A hybrid sparse-dense candidate ranking engine designed to evaluate 100,000+ candidates for the **Senior AI Engineer — Founding Team** role at Redrob AI. This engine combines fast, deterministic keyword analytics with pre-computed semantic embeddings to deliver highly accurate matches while strictly filtering out automated honeypots and "keyword stuffers".

## Overview

The engine is built around a two-stage architecture to respect strict offline processing limits and rapid online evaluation requirements:

1. **Offline Pipeline (Phases 1 & 2):** Parses candidate profiles, normalizes nested schemas, computes weighted keyword scores, and generates heavy semantic embeddings locally.
2. **Online Ranker (Phases 3 & 4):** A blazing-fast, CPU-friendly evaluation script that embeds the incoming Job Description, runs matrix-vector similarity over the candidate pool, applies behavioral decay and fraud multipliers, and generates deterministic reasoning.

---

## Architecture Breakdown

### Phase 1: Feature Engineering & Sparse Vocabulary
* **Script:** `candidate_features.py`
* **Purpose:** Normalizes the unstructured, nested candidate JSONL profiles.
* **Mechanism:** 
  * Extracts positive and negative indicators based on curated toolsets and AI methodologies.
  * Employs hierarchical field weighting: A keyword in `career_history[].description` (weight 0.40) is scored much higher than one found purely in an unverified `skills[].name` (weight 0.05).

### Phase 2: Offline Dense Semantic Space Generation
* **Script:** `generate_embeddings.py`
* **Purpose:** Pre-computes semantic representations so the online script doesn't have to embed 100,000 candidates at runtime.
* **Mechanism:** 
  * Consolidates each candidate's title, summary, and career history into a dense text block.
  * Encodes the blocks using a lightweight local model (`sentence-transformers/all-MiniLM-L6-v2`).
  * Serializes the output into a highly compressed NumPy matrix (`candidate_embeddings.npy`) tracked via Git LFS.

### Phase 3: Fast Online Matrix Ranker & Fraud Protection
* **Script:** `main.py`
* **Mechanism:**
  * **Vectorized Scan:** Reads the Job Description dynamically, embeds it, and computes similarity across the 100K pre-computed candidate matrix using a fast NumPy dot product.
  * **Honeypot Sanitizer:** Excludes seeded fraud profiles via "Time-Symmetry" (e.g., claiming 8+ years of experience with tools like Pinecone/Milvus that haven't existed that long).
  * **Behavioral Scaling:** Applies exponential decay multipliers for recruiter responsiveness, notice period availability, and active platform engagement.

### Phase 4: Hybrid Scoring & Deterministic Explanations
* **Script:** `main.py`
* **Mechanism:**
  * Uses a composite match equation combining the Dense Score (65%) and the Sparse Score (35%), scaled by the behavioral and fraud multipliers.
  * Generates programmatic, hallucination-free reasoning templates for the Top 100 candidates based purely on verified profile fields and computed match metrics.

---

## Repository Setup & Usage

### 1. Requirements & LFS
Because this repository contains a large `100K x 384` NumPy matrix, you must use **Git LFS**.

```bash
# Clone the repository
git clone <repo-url>
cd <repo>

# Pull the large pre-computed embedding matrix
git lfs pull
```

### 2. Virtual Environment
Setup a local Python environment and install the required dependencies (including `sentence-transformers`, `numpy`, `pandas`, and `python-docx`):

```bash
python -m venv .venv
# Activate environment (Windows)
.\.venv\Scripts\activate
# Activate environment (Mac/Linux)
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Running the Pipeline

**Offline Generation (Only if candidate dataset changes):**
```bash
# 1. Generate sparse features
python candidate_features.py --input candidates.jsonl --output full_phase1_features.jsonl

# 2. Generate dense embeddings
python generate_embeddings.py --input full_phase1_features.jsonl --out-matrix candidate_embeddings.npy --out-ids candidate_ids.json
```

**Online Ranking (Evaluator Run):**
```bash
# Rank candidates against the JD and output Top 100 CSV
python main.py --input candidates.jsonl --output team_baseline.csv
```
