"""Pure-Python OCR evaluation metrics (CER, WER, similarity) stratified by orientation."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


def normalize_whitespace(text: str) -> str:
    """Normalize line endings and collapse consecutive spaces while keeping newlines."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.replace("\r\n", "\n").split("\n")]
    return "\n".join(line for line in lines if line)


def levenshtein_distance(seq_a: Sequence, seq_b: Sequence) -> int:
    """Compute exact Levenshtein edit distance in O(min(m, n)) memory."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_sample_metrics(prediction: str, ground_truth: str) -> Dict[str, float]:
    """Return CER, WER, and normalized edit similarity for a single prediction pair."""
    pred_norm = normalize_whitespace(prediction)
    gt_norm = normalize_whitespace(ground_truth)

    char_edits = levenshtein_distance(pred_norm, gt_norm)
    char_len = max(1, len(gt_norm))
    cer = char_edits / char_len

    pred_words = pred_norm.split()
    gt_words = gt_norm.split()
    word_edits = levenshtein_distance(pred_words, gt_words)
    word_len = max(1, len(gt_words))
    wer = word_edits / word_len

    max_chars = max(len(pred_norm), len(gt_norm), 1)
    similarity = max(0.0, 1.0 - (char_edits / max_chars))

    return {
        "char_edits": float(char_edits),
        "char_len": float(len(gt_norm)),
        "word_edits": float(word_edits),
        "word_len": float(len(gt_words)),
        "cer": cer,
        "wer": wer,
        "similarity": similarity,
        "exact_match": 1.0 if pred_norm == gt_norm else 0.0,
    }


def aggregate_records(records: Iterable[dict]) -> dict:
    """Aggregate micro-averaged CER/WER and macro similarity across orientation buckets."""
    totals: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {
            "count": 0.0,
            "char_edits": 0.0,
            "char_len": 0.0,
            "word_edits": 0.0,
            "word_len": 0.0,
            "similarity_sum": 0.0,
            "exact_sum": 0.0,
        }
    )

    for rec in records:
        metrics = compute_sample_metrics(rec["prediction"], rec["ground_truth"])
        for group_key in ("overall", f"bucket:{rec['orientation_bucket']}", f"task:{rec['task']}"):
            agg = totals[group_key]
            agg["count"] += 1.0
            agg["char_edits"] += metrics["char_edits"]
            agg["char_len"] += metrics["char_len"]
            agg["word_edits"] += metrics["word_edits"]
            agg["word_len"] += metrics["word_len"]
            agg["similarity_sum"] += metrics["similarity"]
            agg["exact_sum"] += metrics["exact_match"]

    summary = {}
    for key, agg in sorted(totals.items()):
        c_len = max(1.0, agg["char_len"])
        w_len = max(1.0, agg["word_len"])
        cnt = max(1.0, agg["count"])
        summary[key] = {
            "count": int(agg["count"]),
            "cer": round(agg["char_edits"] / c_len, 4),
            "wer": round(agg["word_edits"] / w_len, 4),
            "similarity": round(agg["similarity_sum"] / cnt, 4),
            "exact_match": round(agg["exact_sum"] / cnt, 4),
        }
    return summary


def evaluate_jsonl(predictions_path: Path) -> dict:
    """Load JSONL records with prediction + ground_truth + bucket metadata and summarize."""
    rows = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return aggregate_records(rows)
