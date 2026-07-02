#!/usr/bin/env python3
"""
Build a deterministic top-100 submission for the Redrob ranking challenge.

Example:
  python3 main.py --input candidates.jsonl --output team_baseline.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
from docx import Document
from sentence_transformers import SentenceTransformer

import candidate_features

INDIA_LOCATION_HINTS = (
    "india",
    "bengaluru",
    "bangalore",
    "hyderabad",
    "pune",
    "gurugram",
    "gurgaon",
    "noida",
    "delhi",
    "mumbai",
    "chennai",
)

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_JD_PATH = "dataset/job_description.docx"
DEFAULT_INPUT_PATH = "dataset/candidates.jsonl"
DEFAULT_EMBEDDINGS_PATH = "candidate_embeddings.npy"
DEFAULT_IDS_PATH = "candidate_ids.json"
MAX_RESPONSE_HOURS = 168.0
ACTIVITY_MULTIPLIER_CAP = 2.5
ALPHA_DENSE = 0.65
BETA_SPARSE = 0.35
SUMMARY_YEARS_PATTERN = r"([0-9]+(?:\.[0-9]+)?)\s+years? of experience"
JD_SKILL_PRIORITY = (
    "learning to rank",
    "information retrieval",
    "semantic search",
    "vector search",
    "hybrid retrieval",
    "recommendation systems",
    "recommendation",
    "ranking",
    "search",
    "embeddings",
    "sentence transformers",
    "sentence-transformers",
    "faiss",
    "elasticsearch",
    "opensearch",
    "pinecone",
    "weaviate",
    "qdrant",
    "milvus",
    "haystack",
    "python",
    "pytorch",
    "tensorflow",
    "mlops",
    "llms",
    "fine-tuning llms",
)
FUTURE_TOOL_RELEASE_YEARS = {
    "pinecone": 2019,
    "milvus": 2019,
    "weaviate": 2019,
    "qdrant": 2021,
    "chroma": 2022,
    "langchain": 2022,
    "llamaindex": 2022,
    "llama index": 2022,
    "chatgpt": 2022,
}


@dataclass
class ScoreComponents:
    dense_score: float
    sparse_score: float
    responsiveness: float
    availability: float
    activity: float
    fraud: float
    experience: float
    location: float
    hybrid_base: float


@dataclass
class ScoredCandidate:
    candidate_id: str
    score: float
    reasoning_data: Dict[str, Any]
    components: ScoreComponents
    fraud_reasons: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank Redrob candidates for the founding AI engineer role.")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Path to .json or .jsonl candidates file.")
    parser.add_argument("--output", default="submission.csv", help="Path to output CSV.")
    parser.add_argument("--top-k", type=int, default=100, help="Number of ranked candidates to emit.")
    parser.add_argument("--jd", default=DEFAULT_JD_PATH, help="Path to the job description .docx file.")
    parser.add_argument("--embeddings", default=DEFAULT_EMBEDDINGS_PATH, help="Path to candidate_embeddings.npy.")
    parser.add_argument("--candidate-ids", default=DEFAULT_IDS_PATH, help="Path to candidate_ids.json.")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="SentenceTransformer model used for dense scoring.")
    parser.add_argument("--score-audit", help="Optional path to write score components for all candidates.")
    return parser.parse_args()


def bounded(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def has_any(text: str, keywords: Sequence[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def experience_fit(years: float) -> float:
    if years <= 0:
        return 0.0
    if 5.5 <= years <= 8.5:
        return 1.0
    if 4.0 <= years < 5.5 or 8.5 < years <= 10.0:
        return 0.78
    if 2.0 <= years < 4.0 or 10.0 < years <= 12.0:
        return 0.45
    return 0.18


def company_size_fit(size: str) -> float:
    weights = {
        "1-10": 1.0,
        "11-50": 0.95,
        "51-200": 0.9,
        "201-500": 0.8,
        "501-1000": 0.72,
        "1001-5000": 0.6,
        "5001-10000": 0.48,
        "10001+": 0.35,
    }
    return weights.get(size, 0.5)


def normalized_response_rate(value: Any) -> float:
    rate = float(value or 0.0)
    if rate > 1.0:
        rate /= 100.0
    return bounded(rate)


def responsiveness_score(signals: Dict[str, Any]) -> float:
    response_rate = normalized_response_rate(signals.get("redrob_recruiter_response_rate"))
    response_time = float(signals.get("redrob_avg_response_time_hours") or MAX_RESPONSE_HOURS)
    capped_response_time = min(max(response_time, 0.0), MAX_RESPONSE_HOURS)
    return response_rate * (1.0 - (capped_response_time / MAX_RESPONSE_HOURS))


def activity_fit(signals: Dict[str, Any]) -> float:
    views = float(signals.get("redrob_profile_views_received_30d") or 0.0)
    search_appearances = float(signals.get("redrob_search_appearance_30d") or 0.0)
    activity = math.log10(max(0.0, views + search_appearances) + 1.0)
    return min(activity, ACTIVITY_MULTIPLIER_CAP)


def availability_fit(signals: Dict[str, Any]) -> float:
    notice = int(signals.get("redrob_notice_period_days") or 0)
    if notice <= 30:
        multiplier = 1.25
    elif notice == 60:
        multiplier = 1.0
    elif notice >= 90:
        multiplier = 0.70
    else:
        multiplier = 0.85

    last_active_days = signals.get("redrob_last_active_days_ago")
    if last_active_days is not None and int(last_active_days) > 90:
        multiplier *= 0.75
    return multiplier


def location_fit(profile: Dict[str, Any], signals: Dict[str, Any]) -> float:
    text = candidate_features.normalize_text(" ".join([profile.get("location", ""), profile.get("country", "")]))
    if has_any(text, INDIA_LOCATION_HINTS):
        return 1.05
    if signals.get("willing_to_relocate"):
        return 1.0
    return 0.78


def documented_years(candidate: Dict[str, Any], features: Dict[str, Any]) -> float:
    profile = candidate.get("profile", {})
    profile_years = float(profile.get("years_of_experience") or 0.0)
    career_years = float(features.get("career_history_total_duration_months") or 0.0) / 12.0
    summary_text = candidate_features.safe_text(profile.get("summary"))
    summary_years = None
    match = re.search(SUMMARY_YEARS_PATTERN, summary_text, flags=re.IGNORECASE)
    if match:
        summary_years = float(match.group(1))

    candidates = [value for value in (profile_years, career_years, summary_years) if value and value > 0]
    if not candidates:
        return 0.0
    if career_years > 0 and profile_years > 0 and abs(profile_years - career_years) > 2.0:
        return round(career_years, 1)
    return round(min(candidates), 1)


def experience_multiplier(years: float) -> float:
    if 5.0 <= years <= 9.0:
        return 1.10
    if 4.0 <= years < 5.0 or 9.0 < years <= 11.0:
        return 1.0
    if 3.0 <= years < 4.0 or 11.0 < years <= 13.0:
        return 0.85
    return 0.65


def read_docx_text(path: Path) -> str:
    document = Document(path)
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    text = "\n".join(paragraphs)
    if not text:
        raise ValueError(f"No readable text found in job description: {path}")
    return text


def load_dense_scores(
    *,
    candidate_ids_path: Path,
    embeddings_path: Path,
    jd_path: Path,
    model_name: str,
) -> Dict[str, float]:
    with candidate_ids_path.open("r", encoding="utf-8") as handle:
        candidate_ids = json.load(handle)
    candidate_embeddings_matrix = np.load(embeddings_path, mmap_mode="r")

    if candidate_embeddings_matrix.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix, found shape {candidate_embeddings_matrix.shape}.")
    if len(candidate_ids) != candidate_embeddings_matrix.shape[0]:
        raise ValueError(
            "Dense artifact mismatch: "
            f"{len(candidate_ids)} candidate IDs for {candidate_embeddings_matrix.shape[0]} embeddings."
        )

    jd_text = read_docx_text(jd_path)
    try:
        model = SentenceTransformer(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load SentenceTransformer model '{model_name}'. "
            "Ensure the model is cached locally or network access is available."
        ) from exc
    jd_vector = model.encode(jd_text, convert_to_numpy=True)
    if jd_vector.shape[0] != candidate_embeddings_matrix.shape[1]:
        raise ValueError(
            "JD vector dimension does not match candidate embeddings: "
            f"{jd_vector.shape[0]} vs {candidate_embeddings_matrix.shape[1]}."
        )
    dense_scores = np.dot(candidate_embeddings_matrix, jd_vector)
    return {candidate_id: float(score) for candidate_id, score in zip(candidate_ids, dense_scores)}


def logical_career_months_since_graduation(candidate: Dict[str, Any]) -> float | None:
    education = candidate.get("education", [])
    end_years = [
        int(item["end_year"])
        for item in education
        if isinstance(item.get("end_year"), int) and item.get("end_year") > 1900
    ]
    if not end_years:
        return None
    return max(0.0, (2026 - min(end_years)) * 12.0)


def fraud_reasons(candidate: Dict[str, Any], features: Dict[str, Any]) -> List[str]:
    reasons: List[str] = []
    profile = candidate.get("profile", {})
    years = float(profile.get("years_of_experience") or 0.0)
    declared_months = max(0.0, years * 12.0)
    career_months = float(features.get("career_history_total_duration_months") or 0.0)
    logical_months = logical_career_months_since_graduation(candidate) or declared_months
    if logical_months > 0 and career_months > logical_months + 24.0 and career_months > logical_months * 1.35:
        reasons.append("career_duration_exceeds_logical_timeline")

    current_year = 2026
    for skill in candidate.get("skills", []):
        skill_name = candidate_features.normalize_text(skill.get("name", ""))
        release_year = FUTURE_TOOL_RELEASE_YEARS.get(skill_name)
        if release_year is None:
            continue
        claimed_years = float(skill.get("duration_months") or 0.0) / 12.0
        possible_years = max(0, current_year - release_year)
        if claimed_years >= 8.0 and claimed_years > possible_years:
            reasons.append(f"impossible_tool_timeline:{skill_name}")

    return reasons


def is_honeypot(candidate: Dict[str, Any], features: Dict[str, Any]) -> bool:
    return bool(fraud_reasons(candidate, features))


def select_reasoning_skills(skills: List[Dict[str, Any]]) -> List[str]:
    by_normalized_name = {
        candidate_features.normalize_text(skill.get("name", "")): candidate_features.safe_text(skill.get("name"))
        for skill in skills
        if candidate_features.safe_text(skill.get("name"))
    }
    selected: List[str] = []
    for priority_name in JD_SKILL_PRIORITY:
        normalized_priority = candidate_features.normalize_text(priority_name)
        if normalized_priority in by_normalized_name and by_normalized_name[normalized_priority] not in selected:
            selected.append(by_normalized_name[normalized_priority])
        if len(selected) == 3:
            return selected

    for skill in skills:
        name = candidate_features.safe_text(skill.get("name"))
        if name and name not in selected:
            selected.append(name)
        if len(selected) == 3:
            break
    return selected


def build_reasoning_data(candidate: Dict[str, Any], features: Dict[str, Any]) -> Dict[str, Any]:
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", [])
    return {
        "years_of_experience": documented_years(candidate, features),
        "current_title": profile.get("current_title") or "unspecified role",
        "skill_names": select_reasoning_skills(skills),
        "recruiter_response_rate": normalized_response_rate(signals.get("recruiter_response_rate")) * 100.0,
        "notice_period_days": int(signals.get("notice_period_days") or 0),
    }


def score_candidate(candidate: Dict[str, Any], dense_scores_map: Dict[str, float]) -> ScoredCandidate:
    features = candidate_features.flatten_candidate(candidate)
    candidate_id = candidate["candidate_id"]
    dense_score = dense_scores_map.get(candidate_id, 0.0)
    sparse_net_score = float(features["phase1_sparse_net_score"])

    reasons = fraud_reasons(candidate, features)
    fraud_multiplier = 0.0 if reasons else 1.0
    responsiveness = responsiveness_score(features)
    availability = availability_fit(features)
    activity = activity_fit(features)
    experience = experience_multiplier(documented_years(candidate, features))
    location = location_fit(candidate.get("profile", {}), candidate.get("redrob_signals", {}))
    hybrid_base = (ALPHA_DENSE * dense_score) + (BETA_SPARSE * sparse_net_score)
    final_score = hybrid_base * responsiveness * availability * activity * experience * location * fraud_multiplier
    components = ScoreComponents(
        dense_score=dense_score,
        sparse_score=sparse_net_score,
        responsiveness=responsiveness,
        availability=availability,
        activity=activity,
        fraud=fraud_multiplier,
        experience=experience,
        location=location,
        hybrid_base=hybrid_base,
    )

    return ScoredCandidate(candidate_id, round(final_score, 6), build_reasoning_data(candidate, features), components, reasons)


def build_reasoning(row: ScoredCandidate, rank: int) -> str:
    skill_names = [name for name in row.reasoning_data["skill_names"] if name]
    skill_text = ", ".join(skill_names) if skill_names else "documented profile skills"
    return (
        f"Ranked at position {rank} due to {row.reasoning_data['years_of_experience']:.1f} years of documented "
        f"experience as a {row.reasoning_data['current_title']}. Documented hands-on competency in "
        f"{skill_text} matches key JD systems. Strong operational metrics include a "
        f"{row.reasoning_data['recruiter_response_rate']:.0f}% recruiter response rate and a "
        f"{row.reasoning_data['notice_period_days']}-day notice window."
    )


def score_candidates(
    candidates: Iterable[Dict[str, Any]],
    dense_scores_map: Dict[str, float],
) -> List[ScoredCandidate]:
    scored = [score_candidate(candidate, dense_scores_map) for candidate in candidates]
    scored.sort(key=lambda item: (-item.score, item.candidate_id))
    return scored


def rank_candidates(
    candidates: Iterable[Dict[str, Any]],
    top_k: int,
    dense_scores_map: Dict[str, float],
) -> List[ScoredCandidate]:
    return score_candidates(candidates, dense_scores_map)[:top_k]


def write_submission(rows: Sequence[ScoredCandidate], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow(
                {
                    "candidate_id": row.candidate_id,
                    "rank": rank,
                    "score": f"{row.score:.4f}",
                    "reasoning": build_reasoning(row, rank),
                }
            )


def write_score_audit(rows: Sequence[ScoredCandidate], output_path: Path) -> None:
    fieldnames = [
        "candidate_id",
        "rank",
        "final_score",
        "dense_score",
        "sparse_score",
        "hybrid_base",
        "responsiveness",
        "availability",
        "activity",
        "experience",
        "location",
        "fraud",
        "fraud_reasons",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow(
                {
                    "candidate_id": row.candidate_id,
                    "rank": rank,
                    "final_score": f"{row.score:.6f}",
                    "dense_score": f"{row.components.dense_score:.6f}",
                    "sparse_score": f"{row.components.sparse_score:.6f}",
                    "hybrid_base": f"{row.components.hybrid_base:.6f}",
                    "responsiveness": f"{row.components.responsiveness:.6f}",
                    "availability": f"{row.components.availability:.6f}",
                    "activity": f"{row.components.activity:.6f}",
                    "experience": f"{row.components.experience:.6f}",
                    "location": f"{row.components.location:.6f}",
                    "fraud": f"{row.components.fraud:.1f}",
                    "fraud_reasons": "|".join(row.fraud_reasons),
                }
            )


def main() -> None:
    args = parse_args()
    dense_scores_map = load_dense_scores(
        candidate_ids_path=Path(args.candidate_ids),
        embeddings_path=Path(args.embeddings),
        jd_path=Path(args.jd),
        model_name=args.model,
    )
    scored = score_candidates(candidate_features.load_candidates(Path(args.input)), dense_scores_map=dense_scores_map)
    ranked = scored[: args.top_k]
    if len(ranked) < args.top_k:
        raise ValueError(f"Only found {len(ranked)} candidates, need at least {args.top_k}.")
    if args.score_audit:
        write_score_audit(scored, Path(args.score_audit))
    write_submission(ranked, Path(args.output))
    print(f"Wrote ranked submission with {len(ranked)} rows to {args.output}")


if __name__ == "__main__":
    main()
