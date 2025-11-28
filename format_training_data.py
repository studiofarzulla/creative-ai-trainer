#!/usr/bin/env python3
"""
Format conversational poetry approval data into Unsloth training format.

Input: JSON file with approved creative samples from conversation
Output: Formatted dataset ready for LoRA training

Expected input format:
{
    "samples": [
        {
            "prompt": "Write a poem about technology anxiety",
            "output": "The generated poem text...",
            "rating": "exact_match"  // or "good", "acceptable"
        },
        ...
    ]
}

Output format: Instruction-response pairs for chat-based fine-tuning
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any


def load_samples(input_path: Path) -> List[Dict[str, Any]]:
    """Load approved samples from JSON file."""
    with open(input_path, 'r') as f:
        data = json.load(f)
    return data.get('samples', [])


def filter_by_rating(samples: List[Dict], min_rating: str = 'good') -> List[Dict]:
    """
    Filter samples by minimum quality rating.

    Rating hierarchy: exact_match > good > acceptable
    """
    rating_scores = {
        'exact_match': 3,
        'good': 2,
        'acceptable': 1
    }

    min_score = rating_scores.get(min_rating, 1)

    filtered = [
        s for s in samples
        if rating_scores.get(s.get('rating', 'acceptable'), 0) >= min_score
    ]

    print(f"Filtered {len(samples)} samples → {len(filtered)} samples (min_rating={min_rating})")
    return filtered


def format_for_chat(samples: List[Dict], system_prompt: str = None) -> List[Dict]:
    """
    Convert samples to chat format for instruction fine-tuning.

    Format:
    {
        "messages": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "prompt"},
            {"role": "assistant", "content": "output"}
        ]
    }
    """
    default_system = (
        "You are a creative writer with a distinctive voice. "
        "Write with authenticity, emotional depth, and unique perspective."
    )

    system = system_prompt or default_system

    formatted = []
    for sample in samples:
        formatted.append({
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": sample['prompt']},
                {"role": "assistant", "content": sample['output']}
            ]
        })

    return formatted


def save_formatted_data(data: List[Dict], output_path: Path):
    """Save formatted training data as JSONL (one sample per line)."""
    with open(output_path, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')

    print(f"Saved {len(data)} training samples to {output_path}")


def print_sample(data: List[Dict], index: int = 0):
    """Print a sample for inspection."""
    if not data:
        print("No samples to display")
        return

    sample = data[index]
    print("\n" + "="*80)
    print(f"SAMPLE {index + 1}/{len(data)}")
    print("="*80)
    for msg in sample['messages']:
        print(f"\n[{msg['role'].upper()}]")
        print(msg['content'])
    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Format creative samples for LoRA training"
    )
    parser.add_argument(
        'input',
        type=Path,
        help='Input JSON file with approved samples'
    )
    parser.add_argument(
        '-o', '--output',
        type=Path,
        default=Path('training_data.jsonl'),
        help='Output JSONL file (default: training_data.jsonl)'
    )
    parser.add_argument(
        '--min-rating',
        choices=['exact_match', 'good', 'acceptable'],
        default='good',
        help='Minimum quality rating to include (default: good)'
    )
    parser.add_argument(
        '--system-prompt',
        type=str,
        help='Custom system prompt (optional)'
    )
    parser.add_argument(
        '--show-sample',
        action='store_true',
        help='Print first sample for inspection'
    )

    args = parser.parse_args()

    # Load and process
    print(f"Loading samples from {args.input}...")
    samples = load_samples(args.input)

    print(f"Found {len(samples)} total samples")

    # Filter by rating
    filtered = filter_by_rating(samples, args.min_rating)

    if len(filtered) == 0:
        print("ERROR: No samples passed filtering. Adjust --min-rating or check input data.")
        return 1

    # Format for training
    formatted = format_for_chat(filtered, args.system_prompt)

    # Show sample if requested
    if args.show_sample:
        print_sample(formatted)

    # Save
    save_formatted_data(formatted, args.output)

    print(f"\n✓ Ready for training with {len(formatted)} samples")
    print(f"  Next step: python train_lora.py --data {args.output}")

    return 0


if __name__ == '__main__':
    exit(main())
