#!/usr/bin/env python3
"""
Phase 2: Offline Dense Semantic Space Generation

This script processes the flattened candidate features (from Phase 1) and generates
a serialized dense embedding matrix for the online ranking script (Phase 3).
It saves the embeddings as a .npy file and the corresponding candidate IDs to a JSON file.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator

import numpy as np
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate dense embeddings for candidates offline.")
    parser.add_argument("--input", required=True, help="Path to Phase 1 output JSONL (e.g., phase1_features.jsonl).")
    parser.add_argument("--out-matrix", default="candidate_embeddings.npy", help="Path to save the .npy embedding matrix.")
    parser.add_argument("--out-ids", default="candidate_ids.json", help="Path to save the ordered candidate IDs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for embedding generation.")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2", help="SentenceTransformer model name.")
    parser.add_argument("--float16", action="store_true", help="Cast embeddings to float16 to save space.")
    return parser.parse_args()

def load_features(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    logging.warning(f"Failed to parse JSON on line {line_num}")

def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    
    if not input_path.exists():
        logging.error(f"Input file not found: {input_path}")
        return

    logging.info(f"Loading candidate features from {input_path}")
    
    candidate_ids = []
    text_blocks = []
    
    for row in load_features(input_path):
        candidate_id = row.get("candidate_id")
        text_block = row.get("phase1_dense_text_block")
        
        if not candidate_id or not text_block:
            continue
            
        candidate_ids.append(candidate_id)
        text_blocks.append(text_block)

    num_candidates = len(candidate_ids)
    logging.info(f"Loaded {num_candidates} valid candidates.")
    
    if num_candidates == 0:
        logging.warning("No candidates found. Exiting.")
        return

    logging.info(f"Loading embedding model: {args.model}")
    model = SentenceTransformer(args.model)
    
    logging.info(f"Generating embeddings (batch size {args.batch_size})...")
    # show_progress_bar is helpful for long-running offline tasks
    embeddings = model.encode(text_blocks, batch_size=args.batch_size, show_progress_bar=True, convert_to_numpy=True)
    
    if args.float16:
        logging.info("Casting embeddings to float16.")
        embeddings = embeddings.astype(np.float16)

    out_matrix_path = Path(args.out_matrix)
    logging.info(f"Saving embedding matrix of shape {embeddings.shape} to {out_matrix_path}")
    np.save(out_matrix_path, embeddings)
    
    out_ids_path = Path(args.out_ids)
    logging.info(f"Saving {len(candidate_ids)} candidate IDs to {out_ids_path}")
    with out_ids_path.open("w", encoding="utf-8") as f:
        json.dump(candidate_ids, f)
        
    logging.info("Phase 2 offline generation complete.")

if __name__ == "__main__":
    main()
