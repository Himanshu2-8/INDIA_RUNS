# Phase 3 & 4 Implementation Plan

**To:** The Engineer implementing Phase 3/4
**From:** Phase 1 & 2 Team

We have successfully completed Phase 1 (Sparse Features via `candidate_features.py`) and Phase 2 (Offline Dense Embeddings). We generated a 100K x 384 matrix (`candidate_embeddings.npy`) and an ordered ID mapping (`candidate_ids.json`). Both are committed via Git LFS. 

Your task is to refactor `main.py` to execute the **Fast Online Matrix Ranker, Fraud Protection, and Hybrid Scoring** phases.

---

## 0. Environment & Repository Setup
Before you write any code, you must set up your local environment to handle the large files and dependencies:

1. **Pull the LFS artifacts:** We committed the 150MB+ embedding matrix using Git LFS. After cloning/pulling the repo, make sure to run:
   ```bash
   git lfs pull
   ```
   *(If you skip this, your `candidate_embeddings.npy` file will just be a tiny text pointer file and `numpy.load` will crash!)*
2. **Setup the Virtual Environment:** Create a fresh virtual environment and install the updated requirements (which now includes `sentence-transformers` and `python-docx`):
   ```bash
   python -m venv .venv
   # Activate your venv (e.g., .venv\Scripts\activate on Windows or source .venv/bin/activate on Mac/Linux)
   pip install -r requirements.txt
   ```

---

## 1. Setup & Artifact Loading
At the start of `main.py`, you need to load the offline artifacts into memory.
* Load `candidate_ids.json` into a Python list.
* Load `candidate_embeddings.npy` into a NumPy matrix using `np.load()`.
* Map them into a fast lookup dictionary (e.g., `dense_scores_map = {candidate_id: dense_score}`).

## 2. JD Vectorization (Online Dense Scan)
You must generate the JD vector dynamically at runtime.
1. Read the text from `India_runs_data_and_ai_challenge/job_description.docx` (you can use `python-docx` for this).
2. Load the exact same model we used offline: `SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')`.
3. Encode the JD text into a 1D NumPy array (`jd_vector`).
4. Execute the highly optimized matrix multiplication:
   ```python
   # Dense score for all 100K candidates instantly
   dense_scores = np.dot(candidate_embeddings_matrix, jd_vector)
   ```
5. Zip the resulting `dense_scores` array with the `candidate_ids` list so you can inject the dense score into the candidate evaluation loop.

## 3. The Time-Symmetry Honeypot Sanitizer (Fraud Protection)
Inside the `score_candidate()` function in `main.py`, you need to add logic to catch the dataset's honeypots.
* **Duration Check:** Sum the `duration_months` across all items in `career_history`. If this sum far exceeds their `years_of_experience * 12`, they are a honeypot.
* **Tool Timeline Check:** Look through `skills`. If they claim 8+ years of experience with a tool that hasn't existed for that long (e.g., Pinecone, Milvus), they are a honeypot.
* **Outcome:** If identified as a honeypot, set their Fraud Multiplier ($M_{\text{fraud}}$) to `0.0`.

## 4. Behavioral Scaling Engine
Refactor the existing `activity_fit` and `availability_fit` functions in `main.py` to strictly match the blueprint's math:

1. **Responsiveness:**
   $$S_{\text{responsiveness}} = \text{recruiter\_response\_rate} \times \left(1 - \frac{\text{avg\_response\_time\_hours}}{\max(\text{avg\_response\_time\_hours})}\right)$$
   *(Note: Cap max hours at a reasonable upper bound like 168 hours / 7 days).*

2. **Availability Premium:**
   $$M_{\text{availability}} = \begin{cases} 1.25 & \text{if notice\_period\_days} \le 30 \\ 1.00 & \text{if notice\_period\_days} \le 60 \\ 0.70 & \text{if notice\_period\_days} \ge 90 \end{cases}$$

3. **Activity Factor:**
   $$M_{\text{activity}} = \log_{10}(\text{views\_30d} + \text{search\_appearances\_30d} + 1)$$

## 5. The Composite Match Equation (Phase 4)
In `score_candidate()`, replace the current heuristic `final_score` addition with the pure blueprint equation:

$$\text{Score}_{\text{Final}} = \Big( (0.65 \cdot \text{Score}_{\text{Dense}}) + (0.35 \cdot \text{Score}_{\text{Sparse}}) \Big) \times S_{\text{responsiveness}} \times M_{\text{availability}} \times M_{\text{activity}} \times M_{\text{fraud}}$$

* `Score_Dense` is the dot-product score from Step 2.
* `Score_Sparse` is the `phase1_sparse_net_score` calculated by `candidate_features.flatten_candidate()`.

## 6. Deterministic Explanations
Refactor the `build_reasoning` function to match the exact template provided in the blueprint. **Do not use LLM APIs for the reasoning column.** 
```python
f"Ranked at position due to {candidate['years_of_experience']} years of documented "
f"experience as a {candidate['current_title']}. Verified core hands-on competency in "
f"{', '.join([s['name'] for s in candidate['skills'][:3]])} matches key JD systems. "
f"Strong operational metrics include a {candidate['recruiter_response_rate']}% recruiter "
f"response rate and a {candidate['notice_period_days']}-day notice window."
```
Make sure you inject the dynamic rank integer at the start of the string before exporting the final Top 100 CSV!
