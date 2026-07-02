#!/usr/bin/env python3
"""
Build a deterministic top-100 submission for the Redrob ranking challenge.

Example:
  python3 main.py --input candidates.jsonl --output team_baseline.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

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


@dataclass
class ScoredCandidate:
    candidate_id: str
    score: float
    reasoning: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank Redrob candidates for the founding AI engineer role.")
    parser.add_argument("--input", default="candidates.jsonl", help="Path to .json or .jsonl candidates file.")
    parser.add_argument("--output", default="submission.csv", help="Path to output CSV.")
    parser.add_argument("--top-k", type=int, default=100, help="Number of ranked candidates to emit.")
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


def activity_fit(signals: Dict[str, Any]) -> float:
    active_days = signals.get("redrob_last_active_days_ago")
    response_rate = float(signals.get("redrob_recruiter_response_rate") or 0.0)
    response_time = float(signals.get("redrob_avg_response_time_hours") or 999.0)
    github = float(signals.get("redrob_github_activity_score") or 0.0)
    saved = float(signals.get("redrob_saved_by_recruiters_30d") or 0.0)
    search_appearance = float(signals.get("redrob_search_appearance_30d") or 0.0)

    recency = 0.4 if active_days is None else bounded(1.0 - (active_days / 180.0))
    speed = 1.0 if response_time <= 24 else 0.7 if response_time <= 72 else 0.35 if response_time <= 168 else 0.1
    github_fit = 0.25 if github < 0 else bounded(github / 100.0)
    saved_fit = bounded(saved / 15.0)
    search_fit = bounded(search_appearance / 40.0)

    return (
        0.28 * recency
        + 0.26 * response_rate
        + 0.16 * speed
        + 0.15 * github_fit
        + 0.09 * saved_fit
        + 0.06 * search_fit
    )


def availability_fit(signals: Dict[str, Any]) -> float:
    notice = int(signals.get("redrob_notice_period_days") or 0)
    salary_mid = (
        float(signals.get("redrob_expected_salary_min_lpa") or 0.0)
        + float(signals.get("redrob_expected_salary_max_lpa") or 0.0)
    ) / 2.0

    notice_fit = 1.0 if notice <= 30 else 0.75 if notice <= 60 else 0.35 if notice <= 90 else 0.1
    salary_fit = 0.95 if 12 <= salary_mid <= 45 else 0.7 if 8 <= salary_mid <= 60 else 0.45

    open_to_work = 1.0 if signals.get("redrob_open_to_work_int") else 0.45
    relocate = 1.0 if signals.get("redrob_willing_to_relocate_int") else 0.65

    return 0.42 * notice_fit + 0.24 * open_to_work + 0.18 * relocate + 0.16 * salary_fit


def location_fit(profile: Dict[str, Any], signals: Dict[str, Any]) -> float:
    text = candidate_features.normalize_text(" ".join([profile.get("location", ""), profile.get("country", "")]))
    if has_any(text, INDIA_LOCATION_HINTS):
        return 1.0
    if signals.get("willing_to_relocate"):
        return 0.72
    return 0.4


def score_candidate(candidate: Dict[str, Any]) -> ScoredCandidate:
    features = candidate_features.flatten_candidate(candidate)
    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})

    current_title = profile.get("current_title", "")
    skill_names = {candidate_features.normalize_text(item.get("name", "")) for item in skills}
    years = float(profile.get("years_of_experience") or 0.0)
    positive_role_score = float(features["phase1_positive_role_terms_score"])
    positive_system_score = float(features["phase1_positive_system_terms_score"])
    positive_tools_score = float(features["phase1_positive_tools_terms_score"])
    negative_role_score = float(features["phase1_negative_role_terms_score"])
    negative_background_score = float(features["phase1_negative_background_terms_score"])
    sparse_net_score = float(features["phase1_sparse_net_score"])
    retrieval_hits = int(features["phase1_positive_system_terms_hits"])

    role_fit = bounded(positive_role_score / 1.8)
    retrieval_fit = bounded(positive_system_score / 2.2)
    production_fit = bounded((positive_system_score + positive_tools_score) / 2.8)
    startup_fit = bounded(0.2 + 0.45 * company_size_fit(profile.get("current_company_size", "")))
    experience_score = experience_fit(years)
    activity_score = activity_fit(features)
    availability_score = availability_fit(features)
    geo_score = location_fit(profile, signals)

    skill_bonus = 0.0
    if "python" in skill_names:
        skill_bonus += 0.08
    if any(name in skill_names for name in ("tensorflow", "pytorch", "scikit learn", "xgboost")):
        skill_bonus += 0.04
    if any(name in skill_names for name in ("elasticsearch", "faiss", "pinecone", "weaviate", "milvus")):
        skill_bonus += 0.08

    penalty = 0.0
    penalty += min(0.28, negative_role_score * 0.45)
    penalty += min(0.16, negative_background_score * 0.35)
    if years < 2:
        penalty += 0.18
    if features.get("redrob_notice_period_days", 0) > 90:
        penalty += 0.1
    if not features.get("redrob_verified_email_int"):
        penalty += 0.02
    if not features.get("redrob_verified_phone_int"):
        penalty += 0.02
    if sparse_net_score <= 0:
        penalty += 0.18

    final_score = (
        0.22 * role_fit
        + 0.22 * retrieval_fit
        + 0.15 * production_fit
        + 0.1 * startup_fit
        + 0.1 * experience_score
        + 0.09 * activity_score
        + 0.08 * availability_score
        + 0.04 * geo_score
        + 0.08 * bounded(sparse_net_score / 2.5)
        + skill_bonus
        - penalty
    )
    final_score = round(max(0.0, final_score) * 100.0, 4)

    reasoning = build_reasoning(
        years=years,
        current_title=current_title,
        retrieval_hits=retrieval_hits,
        production_hits=int(features["phase1_positive_tools_terms_hits"]),
        signals=features,
        profile=profile,
        penalty=penalty,
    )
    return ScoredCandidate(candidate["candidate_id"], final_score, reasoning)


def build_reasoning(
    *,
    years: float,
    current_title: str,
    retrieval_hits: int,
    production_hits: int,
    signals: Dict[str, Any],
    profile: Dict[str, Any],
    penalty: float,
) -> str:
    parts = [f"{years:.1f} yrs exp; current role {current_title or 'not specified'}"]

    if retrieval_hits > 0:
        parts.append("clear retrieval/ranking/search evidence")
    elif production_hits > 0:
        parts.append("production ML delivery evidence")
    else:
        parts.append("some ML fit but weaker retrieval depth")

    notice = signals.get("notice_period_days")
    if notice is None:
        notice = signals.get("redrob_notice_period_days")
    response_rate = float(
        signals.get("recruiter_response_rate")
        or signals.get("redrob_recruiter_response_rate")
        or 0.0
    )
    last_active_days = signals.get("last_active_days_ago")
    if last_active_days is None:
        last_active_days = signals.get("redrob_last_active_days_ago")
    location = profile.get("location") or profile.get("country") or "unknown location"

    availability = f"notice {notice}d" if notice is not None else "notice unknown"
    activity = (
        f"active {last_active_days}d ago, recruiter response {response_rate:.0%}"
        if last_active_days is not None
        else f"recent activity unknown, recruiter response {response_rate:.0%}"
    )
    parts.append(f"{availability}; {activity}; based in {location}")

    if penalty >= 0.18:
        parts.append("some fit/risk concerns reflected in score")

    return ". ".join(parts)[:300]


def rank_candidates(candidates: Iterable[Dict[str, Any]], top_k: int) -> List[ScoredCandidate]:
    scored = [score_candidate(candidate) for candidate in candidates]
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
                    "reasoning": row.reasoning,
                }
            )


def main() -> None:
    args = parse_args()
    ranked = rank_candidates(candidate_features.load_candidates(Path(args.input)), top_k=args.top_k)
    if len(ranked) < args.top_k:
        raise ValueError(f"Only found {len(ranked)} candidates, need at least {args.top_k}.")
    write_submission(ranked, Path(args.output))
    print(f"Wrote ranked submission with {len(ranked)} rows to {args.output}")


if __name__ == "__main__":
    main()
