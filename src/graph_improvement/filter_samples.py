#!/usr/bin/env python3
"""
Filter extracted P7 samples to remove erroneous samples identified during review.

Filtering criteria:
1. ADD_NODE: Keep all samples (good quality)
2. UPDATE_NODE:
   - Keep new_evidence samples
   - Filter refinement: only keep if similar_claim has >80% word overlap
3. DEPRECATE_NODE:
   - Keep CONTRADICTS-sourced superseded (explicit relationship)
   - Remove vector-sourced superseded (semantic contradiction too noisy)
   - Filter duplicates: only keep with >60% word overlap
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Any


def word_overlap_similarity(text1: str, text2: str) -> float:
    """Calculate word overlap similarity between two texts."""
    words1 = set(re.findall(r'\w+', text1.lower()))
    words2 = set(re.findall(r'\w+', text2.lower()))
    if not words1 or not words2:
        return 0.0
    return len(words1 & words2) / max(len(words1), len(words2))


def filter_update_node_samples(samples: List[Dict]) -> tuple[List[Dict], Dict[str, int]]:
    """Filter update_node samples based on quality criteria."""
    filtered = []
    stats = {'kept_new_evidence': 0, 'kept_refinement': 0, 'removed_refinement': 0}

    for sample in samples:
        pressure_point = sample.get('pressure_point', '')

        if pressure_point == 'new_evidence':
            # Keep all new_evidence samples
            filtered.append(sample)
            stats['kept_new_evidence'] += 1
        elif pressure_point == 'refinement':
            # Check if similar_claim has high word overlap
            ctx = sample.get('context', {})
            content = ctx.get('properties', {}).get('content', '')
            new_evidence = ctx.get('new_evidence', '')

            # Extract similar claim content from new_evidence
            similar_claim_match = re.search(r'Similar claim.*?:\s*(.+?)(?:\n|$)', new_evidence)
            if similar_claim_match:
                similar_content = similar_claim_match.group(1)
                overlap = word_overlap_similarity(content, similar_content)

                if overlap >= 0.80:
                    filtered.append(sample)
                    stats['kept_refinement'] += 1
                else:
                    stats['removed_refinement'] += 1
            else:
                # No similar claim found, remove
                stats['removed_refinement'] += 1
        else:
            # Keep other types
            filtered.append(sample)

    return filtered, stats


def filter_deprecate_node_samples(samples: List[Dict]) -> tuple[List[Dict], Dict[str, int]]:
    """Filter deprecate_node samples based on quality criteria."""
    filtered = []
    stats = {
        'kept_superseded_contradicts': 0,
        'removed_superseded_vector': 0,
        'kept_duplicate_high_overlap': 0,
        'removed_duplicate_low_overlap': 0
    }

    for sample in samples:
        ctx = sample.get('context', {})
        reason = ctx.get('deprecation_reason', '')
        source_doc = sample.get('source_doc_id', '')

        if reason == 'superseded':
            if 'vector' in source_doc.lower():
                # Vector-sourced superseded - remove (too noisy)
                stats['removed_superseded_vector'] += 1
            else:
                # CONTRADICTS-sourced - keep
                filtered.append(sample)
                stats['kept_superseded_contradicts'] += 1
        elif reason == 'duplicate':
            # Check word overlap
            content1 = ctx.get('node_content', '')
            content2 = ctx.get('replacement_info', '')
            overlap = word_overlap_similarity(content1, content2)

            if overlap >= 0.60:
                filtered.append(sample)
                stats['kept_duplicate_high_overlap'] += 1
            else:
                stats['removed_duplicate_low_overlap'] += 1
        else:
            # Keep other types
            filtered.append(sample)

    return filtered, stats


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Filter P7 samples to remove erroneous entries')
    parser.add_argument('--input-dir', type=str, default='data/p7_graph_editing_raw_v2',
                        help='Input directory with raw samples')
    parser.add_argument('--output-dir', type=str, default='data/p7_graph_editing_filtered_v2',
                        help='Output directory for filtered samples')
    parser.add_argument('--dry-run', action='store_true',
                        help='Only print stats, do not write files')
    args = parser.parse_args()

    input_dir = Path(__file__).parent.parent / args.input_dir
    output_dir = Path(__file__).parent.parent / args.output_dir

    if not input_dir.exists():
        print(f"Error: Input directory {input_dir} does not exist")
        return

    print("=" * 60)
    print("P7 SAMPLE FILTERING")
    print("=" * 60)

    results = {}

    # 1. propose_edge - no filtering needed
    propose_edge_path = input_dir / 'propose_edge.json'
    if propose_edge_path.exists():
        propose_edge = json.load(open(propose_edge_path))
        print(f"\n1. PROPOSE_EDGE: {len(propose_edge)} samples (no filtering)")
        results['propose_edge'] = propose_edge

    # 2. add_node - no filtering needed
    add_node_path = input_dir / 'add_node.json'
    if add_node_path.exists():
        add_node = json.load(open(add_node_path))
        print(f"\n2. ADD_NODE: {len(add_node)} samples (no filtering)")
        results['add_node'] = add_node

    # 3. update_node - filter refinement samples
    update_node_path = input_dir / 'update_node.json'
    if update_node_path.exists():
        update_node = json.load(open(update_node_path))
        filtered, stats = filter_update_node_samples(update_node)
        print(f"\n3. UPDATE_NODE: {len(update_node)} -> {len(filtered)} samples")
        print(f"   Kept new_evidence: {stats['kept_new_evidence']}")
        print(f"   Kept refinement (>80% overlap): {stats['kept_refinement']}")
        print(f"   Removed refinement (low overlap): {stats['removed_refinement']}")
        results['update_node'] = filtered

    # 4. deprecate_node - filter vector-sourced and low-overlap duplicates
    deprecate_node_path = input_dir / 'deprecate_node.json'
    if deprecate_node_path.exists():
        deprecate_node = json.load(open(deprecate_node_path))
        filtered, stats = filter_deprecate_node_samples(deprecate_node)
        print(f"\n4. DEPRECATE_NODE: {len(deprecate_node)} -> {len(filtered)} samples")
        print(f"   Kept superseded (CONTRADICTS): {stats['kept_superseded_contradicts']}")
        print(f"   Removed superseded (vector): {stats['removed_superseded_vector']}")
        print(f"   Kept duplicate (>60% overlap): {stats['kept_duplicate_high_overlap']}")
        print(f"   Removed duplicate (low overlap): {stats['removed_duplicate_low_overlap']}")
        results['deprecate_node'] = filtered

    # Summary
    total_before = sum(len(json.load(open(input_dir / f'{t}.json')))
                       for t in results.keys() if (input_dir / f'{t}.json').exists())
    total_after = sum(len(v) for v in results.values())

    print("\n" + "=" * 60)
    print(f"TOTAL: {total_before} -> {total_after} samples")
    print(f"Removed: {total_before - total_after} samples ({100*(total_before-total_after)/total_before:.1f}%)")
    print("=" * 60)

    # Write output
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

        for task, samples in results.items():
            output_path = output_dir / f'{task}.json'
            with open(output_path, 'w') as f:
                json.dump(samples, f, indent=2)
            print(f"\nSaved {len(samples)} samples to {output_path}")

        # Write metadata
        metadata = {
            'input_dir': str(input_dir),
            'filtering_applied': True,
            'counts': {task: len(samples) for task, samples in results.items()},
            'total_samples': total_after,
        }
        metadata_path = output_dir / 'metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"\nSaved metadata to {metadata_path}")
    else:
        print("\n[DRY RUN - no files written]")


if __name__ == '__main__':
    main()
