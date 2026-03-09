#!/usr/bin/env python3
"""
Phase 7: Analyze Human Reviews

Computes calibration metrics from human reviews to set auto-promotion thresholds.

Outputs:
- Approval rate at different validator thresholds
- Correlation between validator scores and human judgment
- Per-action-type calibration
- Recommended thresholds for auto-promotion

Usage:
    python scripts/p7_analyze_reviews.py \
        --input data/p7_reviews.jsonl \
        --output data/p7_calibration_report.json
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Any, Tuple
from statistics import mean, stdev, correlation


def load_reviews(file_path: str) -> List[Dict[str, Any]]:
    """Load reviews from JSONL file."""
    reviews = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    reviews.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return reviews


def compute_approval_at_threshold(
    reviews: List[Dict[str, Any]],
    score_key: str,
    thresholds: List[float],
) -> Dict[float, Dict[str, Any]]:
    """Compute approval rate at each threshold."""
    results = {}

    for threshold in thresholds:
        above_threshold = [
            r for r in reviews
            if r.get('validator_scores', {}).get(score_key, 0) >= threshold
        ]

        if not above_threshold:
            results[threshold] = {
                'count': 0,
                'approval_rate': None,
                'accepted': 0,
                'rejected': 0,
            }
            continue

        accepted = sum(1 for r in above_threshold if r.get('decision') == 'accept')
        rejected = len(above_threshold) - accepted

        results[threshold] = {
            'count': len(above_threshold),
            'approval_rate': accepted / len(above_threshold),
            'accepted': accepted,
            'rejected': rejected,
        }

    return results


def compute_correlation_with_human(
    reviews: List[Dict[str, Any]],
    score_key: str,
) -> Dict[str, Any]:
    """Compute correlation between a validator score and human total score."""
    validator_scores = []
    human_scores = []

    for r in reviews:
        validator_score = r.get('validator_scores', {}).get(score_key)
        human_score = r.get('total_score')

        if validator_score is not None and human_score is not None:
            validator_scores.append(validator_score)
            human_scores.append(human_score)

    if len(validator_scores) < 3:
        return {
            'correlation': None,
            'sample_size': len(validator_scores),
            'error': 'Insufficient data',
        }

    try:
        corr = correlation(validator_scores, human_scores)
    except Exception as e:
        corr = None

    return {
        'correlation': corr,
        'sample_size': len(validator_scores),
        'validator_mean': mean(validator_scores),
        'validator_stdev': stdev(validator_scores) if len(validator_scores) > 1 else 0,
        'human_mean': mean(human_scores),
        'human_stdev': stdev(human_scores) if len(human_scores) > 1 else 0,
    }


def analyze_by_action_type(reviews: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Analyze reviews by action type."""
    by_type = defaultdict(list)
    for r in reviews:
        action_type = r.get('action_type', 'unknown')
        by_type[action_type].append(r)

    results = {}
    for action_type, type_reviews in by_type.items():
        accepted = sum(1 for r in type_reviews if r.get('decision') == 'accept')
        total = len(type_reviews)

        # Compute mean scores
        validator_scores = [r.get('validator_scores', {}).get('promotion_score', 0) for r in type_reviews]
        human_scores = [r.get('total_score', 0) for r in type_reviews]

        results[action_type] = {
            'count': total,
            'accepted': accepted,
            'rejected': total - accepted,
            'approval_rate': accepted / total if total > 0 else 0,
            'mean_validator_score': mean(validator_scores) if validator_scores else 0,
            'mean_human_score': mean(human_scores) if human_scores else 0,
        }

    return results


def recommend_thresholds(
    reviews: List[Dict[str, Any]],
    target_approval_rate: float = 0.90,
) -> Dict[str, Any]:
    """Recommend auto-promotion thresholds based on calibration data."""

    # Find threshold that achieves target approval rate
    thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    approval_curves = {
        'validation_score': compute_approval_at_threshold(reviews, 'validation_score', thresholds),
        'promotion_score': compute_approval_at_threshold(reviews, 'promotion_score', thresholds),
        'semantic_score': compute_approval_at_threshold(reviews, 'semantic_score', thresholds),
    }

    recommendations = {}

    for score_key, curve in approval_curves.items():
        best_threshold = None
        best_count = 0

        for threshold in sorted(thresholds, reverse=True):
            data = curve[threshold]
            if data['approval_rate'] is not None and data['approval_rate'] >= target_approval_rate:
                if data['count'] > best_count:
                    best_threshold = threshold
                    best_count = data['count']

        recommendations[score_key] = {
            'recommended_threshold': best_threshold,
            'samples_at_threshold': best_count,
            'achieved_approval_rate': curve.get(best_threshold, {}).get('approval_rate') if best_threshold else None,
        }

    # Determine which action types should never auto-promote
    by_type = analyze_by_action_type(reviews)
    never_auto_promote = []

    for action_type, stats in by_type.items():
        if stats['approval_rate'] < 0.50:
            never_auto_promote.append({
                'action_type': action_type,
                'approval_rate': stats['approval_rate'],
                'reason': f"Approval rate {stats['approval_rate']:.1%} < 50%",
            })

    recommendations['never_auto_promote'] = never_auto_promote

    return recommendations


def generate_report(reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate comprehensive calibration report."""

    # Overall stats
    total = len(reviews)
    accepted = sum(1 for r in reviews if r.get('decision') == 'accept')

    # Threshold analysis
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9]

    validation_curve = compute_approval_at_threshold(reviews, 'validation_score', thresholds)
    promotion_curve = compute_approval_at_threshold(reviews, 'promotion_score', thresholds)

    # Correlations
    correlations = {
        'validation_score': compute_correlation_with_human(reviews, 'validation_score'),
        'promotion_score': compute_correlation_with_human(reviews, 'promotion_score'),
        'semantic_score': compute_correlation_with_human(reviews, 'semantic_score'),
        'novelty_score': compute_correlation_with_human(reviews, 'novelty_score'),
        'critic_score': compute_correlation_with_human(reviews, 'critic_score'),
    }

    # By action type
    by_type = analyze_by_action_type(reviews)

    # Recommendations
    recommendations = recommend_thresholds(reviews)

    return {
        'metadata': {
            'generated_at': datetime.now().isoformat(),
            'total_reviews': total,
            'target_approval_rate': 0.90,
        },
        'overall': {
            'total': total,
            'accepted': accepted,
            'rejected': total - accepted,
            'approval_rate': accepted / total if total > 0 else 0,
        },
        'approval_at_threshold': {
            'validation_score': {str(k): v for k, v in validation_curve.items()},
            'promotion_score': {str(k): v for k, v in promotion_curve.items()},
        },
        'correlations': correlations,
        'by_action_type': by_type,
        'recommendations': recommendations,
    }


def print_report(report: Dict[str, Any]):
    """Print human-readable report."""
    print("\n" + "="*70)
    print("PHASE 7 CALIBRATION REPORT")
    print("="*70)

    # Overall
    overall = report['overall']
    print(f"\nOverall Results:")
    print(f"  Total reviews:   {overall['total']}")
    print(f"  Accepted:        {overall['accepted']} ({overall['approval_rate']:.1%})")
    print(f"  Rejected:        {overall['rejected']}")

    # Correlations
    print(f"\nCorrelations (validator score vs human judgment):")
    for score_key, stats in report['correlations'].items():
        corr = stats.get('correlation')
        if corr is not None:
            corr_str = f"{corr:.3f}"
            if corr >= 0.7:
                corr_str += " (strong)"
            elif corr >= 0.4:
                corr_str += " (moderate)"
            else:
                corr_str += " (weak)"
        else:
            corr_str = "N/A"
        print(f"  {score_key}: {corr_str}")

    # Approval curves
    print(f"\nApproval Rate at Validation Score Thresholds:")
    for threshold, data in sorted(report['approval_at_threshold']['validation_score'].items()):
        rate = data.get('approval_rate')
        if rate is not None:
            print(f"  >= {threshold}: {rate:.1%} ({data['count']} samples)")
        else:
            print(f"  >= {threshold}: N/A (0 samples)")

    # By action type
    print(f"\nResults by Action Type:")
    for action_type, stats in sorted(report['by_action_type'].items(), key=lambda x: -x[1]['count']):
        print(f"  {action_type}:")
        print(f"    Count: {stats['count']}")
        print(f"    Approval: {stats['approval_rate']:.1%}")
        print(f"    Mean validator: {stats['mean_validator_score']:.3f}")
        print(f"    Mean human:     {stats['mean_human_score']:.1f}/8")

    # Recommendations
    print(f"\nRecommendations:")
    recs = report['recommendations']

    for score_key in ['validation_score', 'promotion_score']:
        rec = recs.get(score_key, {})
        threshold = rec.get('recommended_threshold')
        if threshold:
            print(f"  {score_key} threshold: {threshold}")
            print(f"    -> Achieves {rec['achieved_approval_rate']:.1%} approval")
            print(f"    -> Applies to {rec['samples_at_threshold']} samples")
        else:
            print(f"  {score_key}: No threshold achieves 90% approval rate")

    never_auto = recs.get('never_auto_promote', [])
    if never_auto:
        print(f"\n  Action types that should NEVER auto-promote:")
        for item in never_auto:
            print(f"    - {item['action_type']}: {item['reason']}")

    print("\n" + "="*70)


def main():
    parser = argparse.ArgumentParser(description='Analyze human reviews for calibration')
    parser.add_argument(
        '--input', '-i',
        default='data/p7_reviews.jsonl',
        help='Input reviews JSONL file'
    )
    parser.add_argument(
        '--output', '-o',
        default='data/p7_calibration_report.json',
        help='Output calibration report JSON file'
    )
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Only output JSON, no console report'
    )
    args = parser.parse_args()

    # Load reviews
    print(f"Loading reviews from {args.input}...")
    reviews = load_reviews(args.input)
    print(f"Loaded {len(reviews)} reviews")

    if not reviews:
        print("No reviews found. Run human review first with:")
        print(f"  python scripts/p7_human_review_cli.py --output {args.input}")
        return

    # Generate report
    report = generate_report(reviews)

    # Save report
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nCalibration report saved to {output_path}")

    # Print human-readable report
    if not args.quiet:
        print_report(report)


if __name__ == '__main__':
    main()
