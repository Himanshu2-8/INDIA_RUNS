#!/usr/bin/env python3
"""
Phase 1 feature engineering for the Redrob ranking challenge.

This module now does the full sparse side of the blueprint:
1. Normalizes nested candidate records into explicit weighted text fields.
2. Builds consolidated text blocks for later dense embedding work.
3. Scores role/system/tool vocabularies with hierarchical field weighting.
4. Serializes reusable feature rows as JSONL or CSV artifacts.

Examples:
  python3 candidate_features.py --input sample_candidates.json --format pretty --limit 2
  python3 candidate_features.py --input candidates.jsonl --output phase1_features.jsonl
  python3 candidate_features.py --input candidates.jsonl --output phase1_features.csv --csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import date, datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, Iterator, List, Sequence


PROFILE_FIELDS = [
    "anonymized_name",
    "headline",
    "summary",
    "location",
    "country",
    "years_of_experience",
    "current_title",
    "current_company",
    "current_company_size",
    "current_industry",
]

REDROB_SIGNAL_FIELDS = [
    "profile_completeness_score",
    "signup_date",
    "last_active_date",
    "open_to_work_flag",
    "profile_views_received_30d",
    "applications_submitted_30d",
    "recruiter_response_rate",
    "avg_response_time_hours",
    "connection_count",
    "endorsements_received",
    "notice_period_days",
    "preferred_work_mode",
    "willing_to_relocate",
    "github_activity_score",
    "search_appearance_30d",
    "saved_by_recruiters_30d",
    "interview_completion_rate",
    "offer_acceptance_rate",
    "verified_email",
    "verified_phone",
    "linkedin_connected",
]

FIELD_WEIGHTS = {
    "career_description": 0.40,
    "career_title": 0.35,
    "current_title": 0.35,
    "headline_summary": 0.20,
    "skills": 0.05,
}

SPARSE_VOCAB = {
    "positive_role_terms": (
        "ai engineer",
        "ml engineer",
        "machine learning engineer",
        "applied scientist",
        "search engineer",
        "relevance engineer",
        "recommendation engineer",
        "nlp engineer",
        "data scientist",
    ),
    "positive_system_terms": (
        "retrieval",
        "ranking",
        "recommendation",
        "search",
        "matching",
        "semantic search",
        "vector search",
        "embeddings",
        "hybrid search",
        "re-ranker",
        "candidate matching",
        "evaluation framework",
        "ab test",
        "offline evaluation",
        "online evaluation",
    ),
    "positive_tools_terms": (
        "faiss",
        "elasticsearch",
        "opensearch",
        "pinecone",
        "weaviate",
        "qdrant",
        "milvus",
        "sentence-transformers",
        "xgboost",
        "python",
    ),
    "negative_role_terms": (
        "marketing manager",
        "operations manager",
        "hr manager",
        "designer",
        "sales",
        "content writer",
    ),
    "negative_background_terms": (
        "langchain",
        "chatgpt",
    ),
}

TERM_GROUP_ORDER = (
    "positive_role_terms",
    "positive_system_terms",
    "positive_tools_terms",
    "negative_role_terms",
    "negative_background_terms",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Phase 1 sparse features for Redrob candidates.")
    parser.add_argument("--input", required=True, help="Path to .json or .jsonl candidates file.")
    parser.add_argument("--output", help="Optional path to write feature rows.")
    parser.add_argument("--csv", action="store_true", help="Write CSV instead of JSONL.")
    parser.add_argument(
        "--format",
        choices=["jsonl", "pretty"],
        default="jsonl",
        help="When no output path is provided, print JSONL or pretty JSON.",
    )
    parser.add_argument("--limit", type=int, help="Only process the first N candidates.")
    return parser.parse_args()


def load_candidates(path: Path) -> Iterator[Dict[str, Any]]:
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list):
            raise ValueError(f"Expected a list in {path}")
        yield from payload
        return

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_text(value: Any) -> str:
    text = safe_text(value).lower()
    text = re.sub(r"[^a-z0-9+#/. -]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_date(value: str) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def days_since(value: str) -> int | None:
    parsed = parse_date(value)
    if parsed is None:
        return None
    return (date.today() - parsed).days


def joined(items: Iterable[str], separator: str = " | ") -> str:
    return separator.join(item for item in items if item)


def bool_to_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(bool(value))


def average_or_none(values: Iterable[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(mean(vals), 4) if vals else None


def count_term_occurrences(text: str, term: str) -> int:
    if not text or not term:
        return 0
    return len(re.findall(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text))


def score_terms_by_fields(field_texts: Dict[str, str], terms: Sequence[str]) -> Dict[str, Any]:
    total_score = 0.0
    total_hits = 0
    term_hits: Dict[str, int] = {}

    for field_name, weight in FIELD_WEIGHTS.items():
        text = field_texts.get(field_name, "")
        for term in terms:
            hits = count_term_occurrences(text, term)
            if hits:
                total_hits += hits
                total_score += hits * weight
                term_hits[term] = term_hits.get(term, 0) + hits

    matched_terms = sorted(term_hits)
    return {
        "hits": total_hits,
        "score": round(total_score, 4),
        "matched_terms": matched_terms,
        "matched_terms_text": joined(matched_terms, separator=", "),
    }


def consolidate_text(profile: Dict[str, Any], career_history: List[Dict[str, Any]]) -> str:
    blocks = [
        safe_text(profile.get("current_title")),
        safe_text(profile.get("headline")),
        safe_text(profile.get("summary")),
    ]
    career_blocks = [
        " ".join(
            filter(
                None,
                [
                    safe_text(job.get("title")),
                    safe_text(job.get("description")),
                ],
            )
        )
        for job in career_history
    ]
    return normalize_text(" ".join(blocks + career_blocks))


def build_field_texts(candidate: Dict[str, Any]) -> Dict[str, str]:
    profile = candidate.get("profile", {})
    career_history = candidate.get("career_history", [])
    skills = candidate.get("skills", [])

    return {
        "career_description": normalize_text(
            joined((safe_text(item.get("description")) for item in career_history), " ")
        ),
        "career_title": normalize_text(joined((safe_text(item.get("title")) for item in career_history), " ")),
        "current_title": normalize_text(profile.get("current_title")),
        "headline_summary": normalize_text(
            " ".join([safe_text(profile.get("headline")), safe_text(profile.get("summary"))])
        ),
        "skills": normalize_text(joined((safe_text(item.get("name")) for item in skills), " ")),
    }


def flatten_candidate(candidate: Dict[str, Any]) -> Dict[str, Any]:
    profile = candidate.get("profile", {})
    career_history = candidate.get("career_history", [])
    education = candidate.get("education", [])
    skills = candidate.get("skills", [])
    certifications = candidate.get("certifications", [])
    languages = candidate.get("languages", [])
    redrob_signals = candidate.get("redrob_signals", {})
    salary = redrob_signals.get("expected_salary_range_inr_lpa", {})
    assessment_scores = redrob_signals.get("skill_assessment_scores", {})
    field_texts = build_field_texts(candidate)
    consolidated_text = consolidate_text(profile, career_history)

    row: Dict[str, Any] = {
        "candidate_id": candidate.get("candidate_id"),
    }

    for field in PROFILE_FIELDS:
        row[f"profile_{field}"] = profile.get(field)

    for field in REDROB_SIGNAL_FIELDS:
        row[f"redrob_{field}"] = redrob_signals.get(field)

    row["redrob_expected_salary_min_lpa"] = salary.get("min")
    row["redrob_expected_salary_max_lpa"] = salary.get("max")
    row["redrob_last_active_days_ago"] = days_since(redrob_signals.get("last_active_date", ""))
    row["redrob_signup_days_ago"] = days_since(redrob_signals.get("signup_date", ""))
    row["redrob_open_to_work_int"] = bool_to_int(redrob_signals.get("open_to_work_flag"))
    row["redrob_willing_to_relocate_int"] = bool_to_int(redrob_signals.get("willing_to_relocate"))
    row["redrob_verified_email_int"] = bool_to_int(redrob_signals.get("verified_email"))
    row["redrob_verified_phone_int"] = bool_to_int(redrob_signals.get("verified_phone"))
    row["redrob_linkedin_connected_int"] = bool_to_int(redrob_signals.get("linkedin_connected"))
    row["redrob_skill_assessment_count"] = len(assessment_scores)
    row["redrob_skill_assessment_avg"] = average_or_none(assessment_scores.values())
    row["redrob_skill_assessment_max"] = max(assessment_scores.values()) if assessment_scores else None
    row["redrob_skill_assessment_names"] = joined(assessment_scores.keys())

    row["career_history_count"] = len(career_history)
    row["career_history_total_duration_months"] = sum(item.get("duration_months", 0) or 0 for item in career_history)
    row["career_history_current_role_count"] = sum(1 for item in career_history if item.get("is_current"))
    row["career_history_titles"] = joined(safe_text(item.get("title")) for item in career_history)
    row["career_history_companies"] = joined(safe_text(item.get("company")) for item in career_history)
    row["career_history_industries"] = joined(safe_text(item.get("industry")) for item in career_history)
    row["career_history_descriptions"] = joined(safe_text(item.get("description")) for item in career_history)
    row["career_history_company_sizes"] = joined(safe_text(item.get("company_size")) for item in career_history)
    row["career_history_start_dates"] = joined(safe_text(item.get("start_date")) for item in career_history)
    row["career_history_end_dates"] = joined(safe_text(item.get("end_date")) for item in career_history)
    row["career_history_current_titles"] = joined(
        safe_text(item.get("title")) for item in career_history if item.get("is_current")
    )

    row["education_count"] = len(education)
    row["education_institutions"] = joined(safe_text(item.get("institution")) for item in education)
    row["education_degrees"] = joined(safe_text(item.get("degree")) for item in education)
    row["education_fields_of_study"] = joined(safe_text(item.get("field_of_study")) for item in education)
    row["education_tiers"] = joined(safe_text(item.get("tier")) for item in education)
    row["education_end_years"] = joined(str(item.get("end_year", "")) for item in education if item.get("end_year") is not None)

    row["skills_count"] = len(skills)
    row["skills_names"] = joined(safe_text(item.get("name")) for item in skills)
    row["skills_proficiencies"] = joined(safe_text(item.get("proficiency")) for item in skills)
    row["skills_total_endorsements"] = sum(item.get("endorsements", 0) or 0 for item in skills)
    row["skills_avg_endorsements"] = average_or_none(item.get("endorsements") for item in skills)
    row["skills_total_duration_months"] = sum(item.get("duration_months", 0) or 0 for item in skills)
    row["skills_avg_duration_months"] = average_or_none(item.get("duration_months") for item in skills)
    row["skills_expert_count"] = sum(1 for item in skills if item.get("proficiency") == "expert")
    row["skills_advanced_count"] = sum(1 for item in skills if item.get("proficiency") == "advanced")

    row["certifications_count"] = len(certifications)
    row["certification_names"] = joined(safe_text(item.get("name")) for item in certifications)
    row["certification_issuers"] = joined(safe_text(item.get("issuer")) for item in certifications)
    row["certification_years"] = joined(str(item.get("year", "")) for item in certifications if item.get("year") is not None)

    row["languages_count"] = len(languages)
    row["language_names"] = joined(safe_text(item.get("language")) for item in languages)
    row["language_proficiencies"] = joined(safe_text(item.get("proficiency")) for item in languages)

    row["text_current_role"] = " ".join(
        filter(
            None,
            [
                safe_text(profile.get("current_title")),
                safe_text(profile.get("headline")),
                safe_text(profile.get("summary")),
            ],
        )
    )
    row["text_career"] = " ".join(filter(None, [row["career_history_titles"], row["career_history_descriptions"]]))
    row["text_skills"] = row["skills_names"]
    row["text_full_profile"] = " ".join(
        filter(
            None,
            [
                row["text_current_role"],
                row["text_career"],
                row["text_skills"],
                row["education_fields_of_study"],
                row["certification_names"],
            ],
        )
    )

    for field_name, text in field_texts.items():
        row[f"phase1_{field_name}_text"] = text

    row["phase1_dense_text_block"] = consolidated_text

    total_positive_score = 0.0
    total_negative_score = 0.0

    for group_name in TERM_GROUP_ORDER:
        group_result = score_terms_by_fields(field_texts, SPARSE_VOCAB[group_name])
        row[f"phase1_{group_name}_hits"] = group_result["hits"]
        row[f"phase1_{group_name}_score"] = group_result["score"]
        row[f"phase1_{group_name}_matched_terms"] = group_result["matched_terms_text"]

        if group_name.startswith("positive"):
            total_positive_score += group_result["score"]
        else:
            total_negative_score += group_result["score"]

    row["phase1_sparse_positive_score"] = round(total_positive_score, 4)
    row["phase1_sparse_negative_score"] = round(total_negative_score, 4)
    row["phase1_sparse_net_score"] = round(total_positive_score - total_negative_score, 4)

    return row


def flatten_candidates(candidates: Iterable[Dict[str, Any]], limit: int | None = None) -> Iterator[Dict[str, Any]]:
    for index, candidate in enumerate(candidates):
        if limit is not None and index >= limit:
            break
        yield flatten_candidate(candidate)


def write_jsonl(rows: Iterable[Dict[str, Any]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_csv(rows: List[Dict[str, Any]], output_path: Path) -> None:
    if not rows:
        raise ValueError("No rows to write.")
    fieldnames = list(rows[0].keys())
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_rows(rows: List[Dict[str, Any]], fmt: str) -> None:
    for row in rows:
        if fmt == "pretty":
            print(json.dumps(row, indent=2, ensure_ascii=True))
        else:
            print(json.dumps(row, ensure_ascii=True))


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    rows = list(flatten_candidates(load_candidates(input_path), limit=args.limit))

    if args.output:
        output_path = Path(args.output)
        if args.csv:
            write_csv(rows, output_path)
        else:
            write_jsonl(rows, output_path)
        print(f"Wrote {len(rows)} phase-1 feature rows to {output_path}")
        return

    print_rows(rows, args.format)


if __name__ == "__main__":
    main()
