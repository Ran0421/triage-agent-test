"""
Eval Script — GitHub Issue Triage Agent
=========================================
Compares agent output in triage_trace.jsonl against
known ground truth labels and computes:
  - Overall accuracy
  - Per-class precision and recall
  - Duplicate detection accuracy

Run this after triage_agent.py:
    python3 eval.py
"""

import json
from collections import defaultdict

TRACE_LOG = "triage_trace.jsonl"

# ── Ground truth ──────────────────────────────────────────────────────────────
# These are the correct labels for your 7 test issues.
# In a real eval you'd have 50-100 of these.
GROUND_TRUTH = {
    1: {"classification": "bug",       "duplicate_of": None},
    2: {"classification": "feature",   "duplicate_of": None},
    3: {"classification": "question",  "duplicate_of": None},
    4: {"classification": "bug",       "duplicate_of": None},
    5: {"classification": "duplicate", "duplicate_of": 1},
    6: {"classification": "feature",   "duplicate_of": None},
    7: {"classification": "question",  "duplicate_of": None},
}

LABELS = ["bug", "feature", "question", "duplicate"]


def load_trace(path: str) -> dict:
    """Load trace log, return dict keyed by issue number."""
    results = {}
    with open(path) as f:
        for line in f:
            entry = json.loads(line.strip())
            results[entry["issue_number"]] = entry
    return results


def evaluate(trace: dict, truth: dict) -> None:
    print("\n" + "="*60)
    print("EVAL REPORT — GitHub Issue Triage Agent")
    print("="*60)

    # ── Per-issue breakdown ───────────────────────────────────────────────
    print("\n Per-issue results:\n")
    print(f"  {'#':<4} {'Title':<45} {'Predicted':<12} {'Expected':<12} {'✓/✗'}")
    print(f"  {'-'*4} {'-'*45} {'-'*12} {'-'*12} {'-'*4}")

    correct = 0
    errors  = 0
    duplicate_correct = 0
    duplicate_total   = 0

    for issue_num in sorted(truth.keys()):
        expected = truth[issue_num]
        entry    = trace.get(issue_num)

        if not entry or entry.get("error") or not entry.get("result"):
            predicted_label = "ERROR"
            match = "✗"
            errors += 1
        else:
            predicted_label = entry["result"].get("classification", "unknown")
            match = "✓" if predicted_label == expected["classification"] else "✗"
            if predicted_label == expected["classification"]:
                correct += 1

        title = entry["title"] if entry else "unknown"
        print(f"  #{issue_num:<3} {title:<45} {predicted_label:<12} {expected['classification']:<12} {match}")

        # Duplicate reference accuracy
        if expected["classification"] == "duplicate":
            duplicate_total += 1
            if entry and entry.get("result"):
                predicted_dup = entry["result"].get("duplicate_of")
                expected_dup  = expected["duplicate_of"]
                if predicted_dup == expected_dup:
                    duplicate_correct += 1
                    print(f"       {'':4} duplicate_of: #{predicted_dup} ✓")
                else:
                    print(f"       {'':4} duplicate_of: predicted=#{predicted_dup} expected=#{expected_dup} ✗")

    # ── Overall accuracy ──────────────────────────────────────────────────
    total    = len(truth)
    accuracy = correct / total if total > 0 else 0

    print(f"\n{'─'*60}")
    print(f"  Overall accuracy:     {correct}/{total} = {accuracy:.0%}")
    if errors:
        print(f"  Errors (no output):   {errors}")
    if duplicate_total:
        dup_acc = duplicate_correct / duplicate_total
        print(f"  Duplicate reference:  {duplicate_correct}/{duplicate_total} = {dup_acc:.0%}")

    # ── Per-class precision and recall ────────────────────────────────────
    print(f"\n Per-class precision & recall:\n")
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'Support':>10}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10}")

    # Build confusion counts
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for issue_num, expected in truth.items():
        exp_label  = expected["classification"]
        entry      = trace.get(issue_num)
        pred_label = (
            entry["result"].get("classification")
            if entry and entry.get("result") and not entry.get("error")
            else None
        )

        for label in LABELS:
            if exp_label == label and pred_label == label:
                tp[label] += 1
            elif exp_label != label and pred_label == label:
                fp[label] += 1
            elif exp_label == label and pred_label != label:
                fn[label] += 1

    for label in LABELS:
        support   = tp[label] + fn[label]
        precision = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) > 0 else 0
        recall    = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) > 0 else 0
        print(f"  {label:<12} {precision:>9.0%} {recall:>10.0%} {support:>10}")

    # ── Interview talking points ──────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f" Interview talking points:\n")
    print(f"  • Evaluated on {total} manually labelled issues (ground truth set)")
    print(f"  • Overall classification accuracy: {accuracy:.0%}")
    if duplicate_total:
        print(f"  • Duplicate detection accuracy: {duplicate_correct}/{duplicate_total}")
    print(f"  • Identified position bias as key failure mode and fixed")
    print(f"    at the data layer (sort tool response by issue number)")
    print(f"  • Agent is read-only — guardrails block all write operations")
    print(f"  • Full decision trace saved to {TRACE_LOG} for auditability")
    print()


if __name__ == "__main__":
    try:
        trace = load_trace(TRACE_LOG)
    except FileNotFoundError:
        print(f" {TRACE_LOG} not found. Run triage_agent.py first.")
        exit(1)

    evaluate(trace, GROUND_TRUTH)
