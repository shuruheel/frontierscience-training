#!/usr/bin/env python3
"""
Phase 7: Human Review CLI

Interactive CLI for human review of graph action proposals.

Features:
- Displays action details, justification, and validator scores
- Collects rubric scores (0-2 for each of 4 axes)
- Saves reviews incrementally to JSONL
- Supports resume (skips already-reviewed samples)
- Keyboard shortcuts for common actions

Usage:
    python scripts/p7_human_review_cli.py \
        --input data/p7_review_samples.json \
        --output reviews.jsonl

Rubric:
    Schema correctness:     0=Invalid  1=Minor issue  2=Valid
    Semantic plausibility:  0=Nonsense 1=Weak        2=Clear
    Evidence grounding:     0=Fabricated 1=Misattributed 2=Verified
    Graph utility:          0=Noise    1=Neutral      2=Fills gap

Decision: Accept if total >= 6, otherwise Reject
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Set


# ANSI color codes
BOLD = '\033[1m'
RESET = '\033[0m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
BLUE = '\033[94m'
CYAN = '\033[96m'


def load_samples(file_path: str) -> List[Dict[str, Any]]:
    """Load samples from JSON file."""
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data.get('samples', [])


def load_existing_reviews(file_path: str) -> Set[str]:
    """Load already-reviewed action hashes from JSONL file."""
    reviewed = set()
    path = Path(file_path)
    if path.exists():
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        review = json.loads(line)
                        reviewed.add(review.get('action_hash', ''))
                    except json.JSONDecodeError:
                        continue
    return reviewed


def save_review(file_path: str, review: Dict[str, Any]):
    """Append a review to JSONL file."""
    with open(file_path, 'a') as f:
        f.write(json.dumps(review) + '\n')


def clear_screen():
    """Clear terminal screen."""
    print('\033[2J\033[H', end='')


def display_sample(sample: Dict[str, Any], index: int, total: int):
    """Display a sample for review."""
    clear_screen()

    print(f"{BOLD}{'='*70}{RESET}")
    print(f"{BOLD}Review {index}/{total}{RESET}  |  "
          f"{CYAN}Action: {sample['action_type'].upper()}{RESET}  |  "
          f"Stratum: {sample.get('sample_stratum', 'unknown')}")
    print(f"{'='*70}")

    # Key info
    print(f"\n{BOLD}Key Information:{RESET}")
    for key, value in sample.get('key_info', {}).items():
        if isinstance(value, list):
            value = ', '.join(str(v) for v in value)
        print(f"  {key}: {value}")

    # Confidence
    confidence = sample.get('confidence', 0.0)
    conf_color = GREEN if confidence >= 0.8 else YELLOW if confidence >= 0.6 else RED
    print(f"\n  Confidence: {conf_color}{confidence:.2f}{RESET}")

    # Justification (the main thing to evaluate)
    print(f"\n{BOLD}Justification:{RESET}")
    justification = sample.get('justification', '(none)')
    # Word wrap at 70 chars
    words = justification.split()
    line = '  '
    for word in words:
        if len(line) + len(word) + 1 > 70:
            print(line)
            line = '  ' + word
        else:
            line += ' ' + word if line != '  ' else word
    if line.strip():
        print(line)

    # Validator scores (for reference)
    scores = sample.get('scores', {})
    print(f"\n{BOLD}Validator Scores:{RESET}")
    print(f"  Promotion Score: {scores.get('promotion_score', 0):.3f}")
    print(f"  Validation:      {scores.get('validation_score', 0):.3f}")
    print(f"  Semantic:        {scores.get('semantic_score', 0):.3f}")
    print(f"  Novelty:         {scores.get('novelty_score', 0):.3f}")
    print(f"  Critic:          {scores.get('critic_score', 0):.3f}")

    # Temporal info
    print(f"\n{BOLD}Temporal Info:{RESET}")
    print(f"  Created at epoch: {sample.get('created_at_epoch', 0)}")
    print(f"  Epochs survived:  {sample.get('epochs_survived', 0)}")

    print(f"\n{'='*70}")


def get_rubric_score(prompt: str, axis_name: str) -> Optional[int]:
    """Get a rubric score (0-2) from user."""
    descriptions = {
        'schema_correctness': ['Invalid type/rel', 'Minor issue', 'Fully valid'],
        'semantic_plausibility': ['Nonsensical', 'Weak justification', 'Clear logic'],
        'evidence_grounding': ['Fabricated', 'Misattributed', 'Verified'],
        'graph_utility': ['Creates noise', 'Neutral', 'Fills gap'],
    }

    desc = descriptions.get(axis_name, ['0', '1', '2'])

    print(f"\n{BOLD}{prompt}{RESET}")
    print(f"  [0] {desc[0]}")
    print(f"  [1] {desc[1]}")
    print(f"  [2] {desc[2]}")
    print(f"  [s] Skip this sample")
    print(f"  [q] Quit review session")

    while True:
        try:
            response = input(f"  Enter score (0/1/2/s/q): ").strip().lower()
            if response == 'q':
                return None
            if response == 's':
                return -1  # Signal to skip
            if response in ('0', '1', '2'):
                return int(response)
            print(f"  {RED}Invalid input. Enter 0, 1, 2, s, or q.{RESET}")
        except EOFError:
            return None
        except KeyboardInterrupt:
            return None


def get_notes() -> str:
    """Get optional reviewer notes."""
    print(f"\n{BOLD}Reviewer notes (optional, press Enter to skip):{RESET}")
    try:
        notes = input("  > ").strip()
        return notes
    except (EOFError, KeyboardInterrupt):
        return ""


def review_sample(sample: Dict[str, Any], index: int, total: int) -> Optional[Dict[str, Any]]:
    """Conduct review of a single sample."""
    display_sample(sample, index, total)

    rubric_scores = {}

    # Collect rubric scores
    axes = [
        ('schema_correctness', 'Schema Correctness'),
        ('semantic_plausibility', 'Semantic Plausibility'),
        ('evidence_grounding', 'Evidence Grounding'),
        ('graph_utility', 'Graph Utility'),
    ]

    for axis_key, axis_name in axes:
        score = get_rubric_score(axis_name + ':', axis_key)
        if score is None:
            return None  # Quit
        if score == -1:
            return {'skipped': True}  # Skip this sample
        rubric_scores[axis_key] = score

    # Calculate total and decision
    total_score = sum(rubric_scores.values())
    decision = 'accept' if total_score >= 6 else 'reject'

    # Show result
    decision_color = GREEN if decision == 'accept' else RED
    print(f"\n{BOLD}Total Score: {total_score}/8{RESET}")
    print(f"{BOLD}Decision: {decision_color}{decision.upper()}{RESET}")

    # Get notes
    notes = get_notes()

    # Confirm
    print(f"\n{BOLD}Confirm this review? (y/n/r to redo){RESET}")
    try:
        confirm = input("  > ").strip().lower()
        if confirm == 'r':
            return review_sample(sample, index, total)  # Redo
        if confirm != 'y':
            return {'skipped': True}  # Skip
    except (EOFError, KeyboardInterrupt):
        return None

    return {
        'action_hash': sample['action_hash'],
        'action_type': sample['action_type'],
        'sample_stratum': sample.get('sample_stratum', 'unknown'),
        'validator_scores': sample.get('scores', {}),
        'rubric_scores': rubric_scores,
        'total_score': total_score,
        'decision': decision,
        'reviewer_notes': notes,
        'reviewed_at': datetime.now().isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(description='Interactive human review CLI')
    parser.add_argument(
        '--input', '-i',
        default='data/p7_review_samples.json',
        help='Input samples JSON file'
    )
    parser.add_argument(
        '--output', '-o',
        default='data/p7_reviews.jsonl',
        help='Output reviews JSONL file'
    )
    parser.add_argument(
        '--start', '-s',
        type=int,
        default=1,
        help='Start from this review number (1-indexed)'
    )
    args = parser.parse_args()

    # Load samples
    print(f"Loading samples from {args.input}...")
    samples = load_samples(args.input)
    print(f"Loaded {len(samples)} samples")

    # Load existing reviews
    reviewed = load_existing_reviews(args.output)
    print(f"Found {len(reviewed)} existing reviews")

    # Filter to unreviewed samples
    samples_to_review = [s for s in samples if s['action_hash'] not in reviewed]

    # Apply start offset
    if args.start > 1:
        samples_to_review = samples_to_review[args.start - 1:]

    if not samples_to_review:
        print("All samples have been reviewed!")
        return

    print(f"\n{len(samples_to_review)} samples remaining to review")
    print(f"\nPress Enter to start reviewing...")
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        return

    # Review loop
    reviewed_count = 0
    accepted_count = 0
    rejected_count = 0

    for i, sample in enumerate(samples_to_review, start=1):
        result = review_sample(sample, i, len(samples_to_review))

        if result is None:
            # User quit
            print(f"\n{YELLOW}Review session ended.{RESET}")
            break

        if result.get('skipped'):
            print(f"\n{YELLOW}Skipped sample.{RESET}")
            continue

        # Save review
        save_review(args.output, result)
        reviewed_count += 1

        if result['decision'] == 'accept':
            accepted_count += 1
        else:
            rejected_count += 1

        print(f"\n{GREEN}Review saved!{RESET}")
        print(f"Progress: {reviewed_count} reviewed, {accepted_count} accepted, {rejected_count} rejected")
        print(f"\nPress Enter for next sample (or q to quit)...")

        try:
            next_action = input().strip().lower()
            if next_action == 'q':
                break
        except (EOFError, KeyboardInterrupt):
            break

    # Final summary
    clear_screen()
    print(f"\n{BOLD}Review Session Complete{RESET}")
    print(f"{'='*40}")
    print(f"Reviewed: {reviewed_count}")
    print(f"Accepted: {accepted_count} ({100*accepted_count/max(1,reviewed_count):.1f}%)")
    print(f"Rejected: {rejected_count} ({100*rejected_count/max(1,reviewed_count):.1f}%)")
    print(f"\nReviews saved to: {args.output}")
    print(f"\nNext step: Analyze reviews with:")
    print(f"  python scripts/p7_analyze_reviews.py --input {args.output}")


if __name__ == '__main__':
    main()
