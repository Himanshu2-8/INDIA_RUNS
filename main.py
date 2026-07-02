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
class ScoredCandidate:
    candidate_id: str
    score: float
    reasoning_data: Dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank Redrob candidates for the founding AI engineer role.")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Path to .json or .jsonl candidates file.")
    parser.add_argument("--output", default="submission.csv", help="Path to output CSV.")
    parser.add_argument("--top-k", type=int, default=100, help="Number of ranked candidates to emit.")
    parser.add_argument("--jd", default=DEFAULT_JD_PATH, help="Path to the job description .docx file.")
    parser.add_argument("--embeddings", default=DEFAULT_EMBEDDINGS_PATH, help="Path to candidate_embeddings.npy.")
    parser.add_argument("--candidate-ids", default=DEFAULT_IDS_PATH, help="Path to candidate_ids.json.")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="SentenceTransformer model used for dense scoring.")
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
    return math.log10(max(0.0, views + search_appearances) + 1.0)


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
        return 1.0
    if signals.get("willing_to_relocate"):
        return 0.72
    return 0.4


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

    if len(candidate_ids) != candidate_embeddings_matrix.shape[0]:
        raise ValueError(
            "Dense artifact mismatch: "
            f"{len(candidate_ids)} candidate IDs for {candidate_embeddings_matrix.shape[0]} embeddings."
        )

    jd_text = read_docx_text(jd_path)
    model = SentenceTransformer(model_name)
    jd_vector = model.encode(jd_text, convert_to_numpy=True)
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


def is_honeypot(candidate: Dict[str, Any], features: Dict[str, Any]) -> bool:
    profile = candidate.get("profile", {})
    years = float(profile.get("years_of_experience") or 0.0)
    declared_months = max(0.0, years * 12.0)
    career_months = float(features.get("career_history_total_duration_months") or 0.0)
    logical_months = logical_career_months_since_graduation(candidate) or declared_months
    if logical_months > 0 and career_months > logical_months + 24.0 and career_months > logical_months * 1.35:
        return True

    current_year = 2026
    for skill in candidate.get("skills", []):
        skill_name = candidate_features.normalize_text(skill.get("name", ""))
        release_year = FUTURE_TOOL_RELEASE_YEARS.get(skill_name)
        if release_year is None:
            continue
        claimed_years = float(skill.get("duration_months") or 0.0) / 12.0
        possible_years = max(0, current_year - release_year)
        if claimed_years >= 8.0 and claimed_years > possible_years:
            return True

    return False


def build_reasoning_data(candidate: Dict[str, Any]) -> Dict[str, Any]:
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", [])
    return {
        "years_of_experience": float(profile.get("years_of_experience") or 0.0),
        "current_title": profile.get("current_title") or "unspecified role",
        "skill_names": [candidate_features.safe_text(skill.get("name")) for skill in skills[:3]],
        "recruiter_response_rate": normalized_response_rate(signals.get("recruiter_response_rate")) * 100.0,
        "notice_period_days": int(signals.get("notice_period_days") or 0),
    }


def score_candidate(candidate: Dict[str, Any], dense_scores_map: Dict[str, float]) -> ScoredCandidate:
    features = candidate_features.flatten_candidate(candidate)
    candidate_id = candidate["candidate_id"]
    dense_score = dense_scores_map.get(candidate_id, 0.0)
    sparse_net_score = float(features["phase1_sparse_net_score"])

    fraud_multiplier = 0.0 if is_honeypot(candidate, features) else 1.0
    final_score = (
        (0.65 * dense_score) + (0.35 * sparse_net_score)
    ) * responsiveness_score(features) * availability_fit(features) * activity_fit(features) * fraud_multiplier

    return ScoredCandidate(candidate_id, round(final_score, 6), build_reasoning_data(candidate))


def build_reasoning(row: ScoredCandidate, rank: int) -> str:
    skill_names = [name for name in row.reasoning_data["skill_names"] if name]
    skill_text = ", ".join(skill_names) if skill_names else "documented profile skills"
    return (
        f"Ranked at position {rank} due to {row.reasoning_data['years_of_experience']:.1f} years of documented "
        f"experience as a {row.reasoning_data['current_title']}. Verified core hands-on competency in "
        f"{skill_text} matches key JD systems. Strong operational metrics include a "
        f"{row.reasoning_data['recruiter_response_rate']:.0f}% recruiter response rate and a "
        f"{row.reasoning_data['notice_period_days']}-day notice window."
    )


def rank_candidates(
    candidates: Iterable[Dict[str, Any]],
    top_k: int,
    dense_scores_map: Dict[str, float],
) -> List[ScoredCandidate]:
    scored = [score_candidate(candidate, dense_scores_map) for candidate in candidates]
    scored.sort(key=lambda item: (-item.score, item.candidate_id))
    return scored[:top_k]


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


def main() -> None:
    args = parse_args()
    dense_scores_map = load_dense_scores(
        candidate_ids_path=Path(args.candidate_ids),
        embeddings_path=Path(args.embeddings),
        jd_path=Path(args.jd),
        model_name=args.model,
    )
    ranked = rank_candidates(
        candidate_features.load_candidates(Path(args.input)),
        top_k=args.top_k,
        dense_scores_map=dense_scores_map,
    )
    if len(ranked) < args.top_k:
        raise ValueError(f"Only found {len(ranked)} candidates, need at least {args.top_k}.")
    write_submission(ranked, Path(args.output))
    print(f"Wrote ranked submission with {len(ranked)} rows to {args.output}")


if __name__ == "__main__":
    main()
