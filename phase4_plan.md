# Phase 4 Implementation Plan: Hybrid Scoring, Explanations, and Final Submission

**To:** The Engineer finalizing Phase 4
**From:** Phase 3 Implementation Team

Phase 1 and Phase 2 are complete, and Phase 3 is now implemented in `main.py`. The current script loads dense artifacts, vectorizes the JD, performs the dense matrix scan, applies fraud protection, computes hybrid scores, writes `submission.csv`, and passes `validate_submission.py`.

This plan focuses on making Phase 4 submission-ready: score quality, deterministic explanations, false-positive control, runtime safety, and reproducible validation.

---

## 0. Current Repository State

Important files:

* `candidate_features.py`
  * Builds sparse candidate features.
  * Produces `phase1_sparse_net_score`.
  * Extracts Redrob behavioral fields.
  * Builds `phase1_dense_text_block` used by offline embeddings.
* `generate_embeddings.py`
  * Generates the offline candidate embedding matrix.
  * Uses `sentence-transformers/all-MiniLM-L6-v2`.
  * Writes `candidate_embeddings.npy` and `candidate_ids.json`.
* `main.py`
  * Online evaluator script.
  * Loads `candidate_ids.json` and `candidate_embeddings.npy`.
  * Reads `dataset/job_description.docx`.
  * Encodes the JD with the same MiniLM model.
  * Computes `dense_scores = np.dot(candidate_embeddings_matrix, jd_vector)`.
  * Scores each candidate with the hybrid equation.
  * Writes final CSV.
* `validate_submission.py`
  * Validates output schema, row count, ranks, score ordering, duplicate IDs, and tie-breaks.
* `submission.csv`
  * Current generated top-100 output.

Current modified files:

* `main.py`
* `requirements.txt`

Current untracked/generated files:

* `dataset/`
* `__pycache__/`
* `sample_phase3_submission.csv`
* `submission.csv`

---

## 1. Phase 4 Objective

Phase 4 should produce a deterministic, valid, high-quality top-100 submission using this equation:

```text
Score_Final =
  ((0.65 * Score_Dense) + (0.35 * Score_Sparse))
  * S_responsiveness
  * M_availability
  * M_activity
  * M_fraud
```

Primary deliverables:

1. Stable hybrid scoring.
2. Correct fraud multiplier behavior.
3. Programmatic, hallucination-free explanations.
4. Valid top-100 CSV.
5. Repeatable validation workflow.
6. Runtime and disk usage within challenge limits.

---

## 2. Composite Scoring Finalization

### 2.1 Confirm Dense Score Semantics

Current behavior:

```python
dense_scores = np.dot(candidate_embeddings_matrix, jd_vector)
```

Action items:

1. Confirm offline candidate embeddings were generated with the same model:
   `sentence-transformers/all-MiniLM-L6-v2`.
2. Confirm `candidate_ids.json` length matches `candidate_embeddings.npy.shape[0]`.
3. Confirm the loaded matrix is not a Git LFS pointer file.
4. Decide whether to normalize dense scores.

Recommendation:

Keep current raw dot product if the offline embeddings are already normalized by `SentenceTransformer.encode`. If score spread looks unstable, add explicit normalization:

```python
jd_vector = jd_vector / np.linalg.norm(jd_vector)
candidate_embeddings_matrix = candidate_embeddings_matrix / np.linalg.norm(
    candidate_embeddings_matrix,
    axis=1,
    keepdims=True,
)
```

Only add this if empirical ranking quality improves, because normalizing the full matrix online can add avoidable runtime cost.

### 2.2 Confirm Sparse Score Scale

Current sparse input:

```python
sparse_net_score = features["phase1_sparse_net_score"]
```

Risk:

Sparse scores may be on a different scale from dense scores. Since Phase 4 uses `0.65` and `0.35`, the weights only behave as intended if both inputs are reasonably comparable.

Action items:

1. Inspect score ranges for the full dataset:
   * min/max dense score
   * min/max sparse score
   * mean/median dense score
   * mean/median sparse score
2. Check whether sparse scores dominate the top-100.
3. Check whether dense scores dominate candidates with weak explicit retrieval/search terms.

Recommended diagnostic script:

```powershell
python main.py --input dataset/candidates.jsonl --output submission.csv --top-k 100
python validate_submission.py submission.csv
```

Optional future improvement:

Add a debug mode that writes component scores for analysis:

```csv
candidate_id,dense_score,sparse_score,responsiveness,availability,activity,fraud,final_score
```

Do not include this debug file in the final submission.

---

## 3. False-Positive Filtering and Fraud Protection

Current fraud protection in `main.py`:

1. Career-duration contradiction:
   * Sums `career_history[].duration_months`.
   * Compares against logical months since graduation when education end years exist.
   * Falls back to `years_of_experience * 12`.
2. Tool-timeline contradiction:
   * Flags impossible long usage of modern tools such as Pinecone, Milvus, Qdrant, LangChain, ChatGPT.
3. Fraud outcome:
   * `M_fraud = 0.0`

Action items:

1. Review false positives from the fraud sanitizer.
2. Count how many candidates are flagged.
3. Inspect whether any obvious top candidates are being zeroed out.
4. Keep fraud logic deterministic and conservative.

Recommended helper to add later:

```python
def fraud_reasons(candidate, features) -> list[str]:
    ...
```

This would help audit fraud exclusions without changing final CSV format.

Suggested thresholds:

* Career months contradiction:
  * Flag only if career months exceed logical months by at least 24 months and by at least 35%.
  * This is already implemented.
* Modern tool contradiction:
  * Flag if claimed tool duration is `>= 8` years and exceeds possible years since release.
  * This is already implemented.

---

## 4. Behavioral Multipliers

Current implementation:

```python
S_responsiveness =
  recruiter_response_rate *
  (1 - avg_response_time_hours / 168)
```

```python
M_activity =
  log10(profile_views_received_30d + search_appearance_30d + 1)
```

```python
M_availability =
  1.25 if notice_period_days <= 30
  1.00 if notice_period_days == 60
  0.70 if notice_period_days >= 90
  0.85 otherwise
```

Additionally:

* If `last_active_days_ago > 90`, availability is multiplied by `0.75`.

Action items:

1. Verify response rate is consistently represented as `0.0-1.0`; current code also handles `0-100`.
2. Verify response time is capped at 168 hours.
3. Confirm the activity factor does not overly amplify very high profile views/search appearances.
4. Confirm last-active decay improves rank quality.

Potential tuning:

If activity values dominate the score too much, use:

```python
min(math.log10(views + search + 1), 2.5)
```

This caps the activity multiplier while preserving the blueprint shape.

---

## 5. Deterministic Explanations

Current explanation template:

```text
Ranked at position {rank} due to {years} years of documented experience as a {current_title}.
Verified core hands-on competency in {top_3_skills} matches key JD systems.
Strong operational metrics include a {response_rate}% recruiter response rate and a {notice_days}-day notice window.
```

Requirements:

1. No LLM API calls.
2. No hallucinated claims.
3. Rank integer must be injected dynamically.
4. Explanation must be based only on candidate fields.
5. Output must fit in the `reasoning` column.

Action items:

1. Keep `build_reasoning()` deterministic.
2. Make sure missing fields have safe fallbacks.
3. Avoid claiming "verified" from fields that are not actually verification fields unless the competition blueprint accepts this phrasing.
4. Optionally replace "Verified" with "Documented" if conservative wording is preferred.

Recommended final wording:

```python
f"Ranked at position {rank} due to {years:.1f} years of documented "
f"experience as a {current_title}. Documented hands-on competency in "
f"{skill_text} matches key JD systems. Strong operational metrics include a "
f"{response_rate:.0f}% recruiter response rate and a {notice_days}-day notice window."
```

This reduces overclaiming while preserving the blueprint intent.

---

## 6. Top-100 Selection

Current behavior:

```python
scored.sort(key=lambda item: (-item.score, item.candidate_id))
return scored[:top_k]
```

This satisfies validator tie-break expectations:

1. Higher score first.
2. If scores tie, `candidate_id` ascending.

Action items:

1. Keep deterministic sorting.
2. Keep scores formatted to four decimals in the CSV.
3. Confirm exactly 100 rows for final submission.
4. Confirm ranks are `1` through `100`.

Validation command:

```powershell
python validate_submission.py submission.csv
```

Expected output:

```text
Submission is valid.
```

---

## 7. Runtime and Resource Constraints

Current runtime characteristics:

* Loads a 100K x 384 matrix from `candidate_embeddings.npy`.
* Uses `np.load(..., mmap_mode="r")` to reduce memory pressure.
* Performs one dense matrix dot product.
* Streams candidates from JSONL for scoring.
* Writes one small CSV.

Risks:

1. `SentenceTransformer` may try to access Hugging Face if the model is not cached.
2. The evaluator may not allow network access.
3. `dataset/` and model cache paths may differ from local paths.

Action items:

1. Confirm challenge environment will have model access.
2. If network is disallowed, bundle/cache the model or update instructions to pre-download it.
3. Keep artifacts in repo root unless challenge rules require another location.
4. Avoid generating debug files during final evaluator runs.

Potential hardening:

Add an explicit error message if model loading fails:

```python
try:
    model = SentenceTransformer(model_name)
except Exception as exc:
    raise RuntimeError(
        "Could not load SentenceTransformer model. Ensure the model is cached or available."
    ) from exc
```

---

## 8. Final Validation Checklist

Run these before submission:

```powershell
python -m py_compile main.py candidate_features.py generate_embeddings.py validate_submission.py
python main.py --input dataset/candidates.jsonl --output submission.csv --top-k 100
python validate_submission.py submission.csv
```

Inspect output:

```powershell
Get-Content submission.csv -TotalCount 6
```

Expected properties:

* Header is exactly:
  `candidate_id,rank,score,reasoning`
* Exactly 100 data rows.
* Candidate IDs match `CAND_XXXXXXX`.
* Ranks are unique from 1 to 100.
* Scores are non-increasing.
* Equal-score tie-breaks use ascending `candidate_id`.
* Reasoning includes the dynamic rank.

---

## 9. Submission Hygiene

Before committing or packaging:

1. Do not commit `__pycache__/`.
2. Confirm whether `dataset/` should be committed.
3. Confirm whether `submission.csv` should be committed or only submitted externally.
4. Keep `candidate_embeddings.npy` and `candidate_ids.json` under Git LFS.
5. Keep `requirements.txt` updated:

```text
rapidfuzz
numpy
pandas
sentence-transformers
python-docx
```

Recommended `.gitignore` entries if not already present:

```text
__pycache__/
*.pyc
sample_phase3_submission.csv
```

Do not ignore `submission.csv` if the competition expects it in the repo.

---

## 10. Phase 4 Acceptance Criteria

Phase 4 is complete when:

1. `main.py` computes:
   * dense score
   * sparse score
   * responsiveness score
   * availability multiplier
   * activity multiplier
   * fraud multiplier
   * final hybrid score
2. Fraud candidates receive `M_fraud = 0.0`.
3. Top-100 selection is deterministic.
4. Reasoning is generated without LLM calls.
5. `submission.csv` passes `validate_submission.py`.
6. The full run completes within resource limits.
7. The final output is reproducible from a clean checkout with the LFS artifacts available.

---

## 11. Suggested Next Engineering Tasks

Priority order:

1. Add a temporary local score-audit mode for dense/sparse/multiplier distributions.
2. Inspect the top 100 and bottom of the top 100 for obvious false positives.
3. Count and review fraud-flagged candidates.
4. Decide whether to cap `M_activity`.
5. Decide whether explanation wording should use "Verified" or "Documented".
6. Regenerate and validate `submission.csv`.
7. Remove or ignore generated cache/debug files before final handoff.

