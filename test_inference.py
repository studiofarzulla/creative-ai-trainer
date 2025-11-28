#!/usr/bin/env python3
"""
Test LoRA adapter inference and compare against base model.

Generates creative outputs with both base model and LoRA-enhanced model
to evaluate voice capture fidelity.

Usage:
    # Generate with LoRA
    python test_inference.py --lora output/lora_adapter --prompt "Write about AI anxiety"

    # Compare base vs LoRA
    python test_inference.py --lora output/lora_adapter --compare
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict, Optional
import torch
from unsloth import FastLanguageModel


def load_model_and_lora(
    model_name: str,
    lora_path: Optional[Path] = None,
    max_seq_length: int = 2048,
    load_in_4bit: bool = True
):
    """
    Load base model with optional LoRA adapter.

    Args:
        model_name: Base model HuggingFace ID
        lora_path: Path to LoRA adapter (if None, uses base model only)
        max_seq_length: Max context length
        load_in_4bit: Use 4-bit quantization
    """
    print(f"\nLoading model: {model_name}")

    if lora_path:
        print(f"Loading LoRA adapter: {lora_path}")
        # Load base model + LoRA
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(lora_path),  # Unsloth loads LoRA from this path
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=load_in_4bit,
        )
    else:
        print("Loading base model only (no LoRA)")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=load_in_4bit,
        )

    # Enable fast inference
    FastLanguageModel.for_inference(model)

    return model, tokenizer


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
) -> str:
    """
    Generate text from prompt.

    Args:
        model: Loaded model
        tokenizer: Tokenizer
        prompt: User prompt
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (higher = more creative)
        top_p: Nucleus sampling threshold
        top_k: Top-k sampling limit
    """
    # Format as chat message
    messages = [
        {
            "role": "system",
            "content": "You are a creative writer with a distinctive voice. Write with authenticity, emotional depth, and unique perspective."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    # Apply chat template
    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Tokenize
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode (skip input prompt)
    generated_text = tokenizer.decode(
        outputs[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    )

    return generated_text.strip()


def compare_outputs(
    base_model_name: str,
    lora_path: Path,
    prompts: List[str],
    max_seq_length: int = 2048,
    **generation_kwargs
):
    """
    Generate outputs from both base model and LoRA model for comparison.
    """
    print("\n" + "="*80)
    print("COMPARISON: Base Model vs LoRA Model")
    print("="*80)

    results = []

    for i, prompt in enumerate(prompts, 1):
        print(f"\n{'─'*80}")
        print(f"PROMPT {i}/{len(prompts)}: {prompt}")
        print(f"{'─'*80}")

        # Generate with base model
        print("\n[Loading base model...]")
        base_model, base_tokenizer = load_model_and_lora(
            model_name=base_model_name,
            lora_path=None,
            max_seq_length=max_seq_length
        )

        print("[Generating with base model...]")
        base_output = generate_text(
            base_model, base_tokenizer, prompt, **generation_kwargs
        )

        print(f"\nBASE MODEL OUTPUT:")
        print(f"{base_output}\n")

        # Free memory
        del base_model, base_tokenizer
        torch.cuda.empty_cache()

        # Generate with LoRA model
        print("[Loading LoRA model...]")
        lora_model, lora_tokenizer = load_model_and_lora(
            model_name=base_model_name,
            lora_path=lora_path,
            max_seq_length=max_seq_length
        )

        print("[Generating with LoRA model...]")
        lora_output = generate_text(
            lora_model, lora_tokenizer, prompt, **generation_kwargs
        )

        print(f"\nLoRA MODEL OUTPUT:")
        print(f"{lora_output}\n")

        # Free memory
        del lora_model, lora_tokenizer
        torch.cuda.empty_cache()

        results.append({
            'prompt': prompt,
            'base_output': base_output,
            'lora_output': lora_output
        })

    return results


def save_comparison(results: List[Dict], output_path: Path):
    """Save comparison results to JSON."""
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Comparison results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Test LoRA inference and compare outputs"
    )
    parser.add_argument(
        '--lora',
        type=Path,
        help='Path to LoRA adapter directory'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='unsloth/Meta-Llama-3.1-8B-Instruct',
        help='Base model name'
    )
    parser.add_argument(
        '--prompt',
        type=str,
        help='Single prompt to generate from'
    )
    parser.add_argument(
        '--prompts-file',
        type=Path,
        help='JSON file with multiple prompts for batch generation'
    )
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Compare base model vs LoRA model side-by-side'
    )
    parser.add_argument(
        '--max-tokens',
        type=int,
        default=512,
        help='Maximum tokens to generate (default: 512)'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.7,
        help='Sampling temperature (default: 0.7)'
    )
    parser.add_argument(
        '--top-p',
        type=float,
        default=0.9,
        help='Nucleus sampling threshold (default: 0.9)'
    )
    parser.add_argument(
        '--output',
        type=Path,
        help='Save results to JSON file'
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.prompt and not args.prompts_file and not args.compare:
        parser.error("Must provide --prompt, --prompts-file, or --compare")

    if args.compare and not args.lora:
        parser.error("--compare requires --lora path")

    generation_kwargs = {
        'max_new_tokens': args.max_tokens,
        'temperature': args.temperature,
        'top_p': args.top_p,
    }

    # Comparison mode
    if args.compare:
        default_prompts = [
            "Write a poem about technology anxiety",
            "Describe the feeling of creative burnout",
            "Write about the relationship between humans and AI",
        ]

        if args.prompts_file:
            with open(args.prompts_file, 'r') as f:
                data = json.load(f)
                prompts = data.get('prompts', default_prompts)
        else:
            prompts = default_prompts

        results = compare_outputs(
            base_model_name=args.model,
            lora_path=args.lora,
            prompts=prompts,
            **generation_kwargs
        )

        if args.output:
            save_comparison(results, args.output)

        return 0

    # Single generation mode
    if args.prompt:
        model, tokenizer = load_model_and_lora(
            model_name=args.model,
            lora_path=args.lora
        )

        output = generate_text(
            model, tokenizer, args.prompt, **generation_kwargs
        )

        print("\n" + "="*80)
        print("GENERATED OUTPUT")
        print("="*80)
        print(output)
        print("="*80 + "\n")

        if args.output:
            with open(args.output, 'w') as f:
                json.dump({
                    'prompt': args.prompt,
                    'output': output,
                    'model': str(args.lora) if args.lora else args.model
                }, f, indent=2)
            print(f"✓ Output saved to {args.output}")

        return 0

    # Batch generation from file
    if args.prompts_file:
        with open(args.prompts_file, 'r') as f:
            data = json.load(f)
            prompts = data.get('prompts', [])

        model, tokenizer = load_model_and_lora(
            model_name=args.model,
            lora_path=args.lora
        )

        results = []
        for i, prompt in enumerate(prompts, 1):
            print(f"\n[{i}/{len(prompts)}] Generating: {prompt[:50]}...")
            output = generate_text(
                model, tokenizer, prompt, **generation_kwargs
            )
            results.append({'prompt': prompt, 'output': output})
            print(output[:100] + "...")

        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n✓ {len(results)} outputs saved to {args.output}")

        return 0


if __name__ == '__main__':
    exit(main())
