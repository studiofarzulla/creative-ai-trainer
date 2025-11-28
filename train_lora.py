#!/usr/bin/env python3
"""
Train LoRA adapter to capture creative voice using Unsloth.

This script fine-tunes a base LLM using approved creative samples,
creating a small LoRA adapter (~50-200MB) that captures individual style.

Usage:
    python train_lora.py --data training_data.jsonl --model llama3-8b --rank 16
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict
import torch
from datasets import Dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments


def load_training_data(data_path: Path) -> List[Dict]:
    """Load JSONL training data."""
    data = []
    with open(data_path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    print(f"Loaded {len(data)} training samples")
    return data


def format_chat_template(example: Dict, tokenizer) -> Dict:
    """Apply chat template to messages."""
    messages = example['messages']
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    return {'text': text}


def setup_model(
    model_name: str,
    max_seq_length: int,
    lora_rank: int,
    load_in_4bit: bool = True
):
    """
    Load base model and configure LoRA.

    Args:
        model_name: HuggingFace model ID (e.g., "meta-llama/Meta-Llama-3-8B")
        max_seq_length: Maximum context length
        lora_rank: LoRA rank (higher = more capacity, slower)
        load_in_4bit: Use 4-bit quantization to save VRAM
    """
    print(f"\nLoading model: {model_name}")
    print(f"  Max sequence length: {max_seq_length}")
    print(f"  LoRA rank: {lora_rank}")
    print(f"  4-bit quantization: {load_in_4bit}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,  # Auto-detect
        load_in_4bit=load_in_4bit,
    )

    # Configure LoRA
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=lora_rank,  # Typically same as rank
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",  # Memory efficient
        random_state=42,
        use_rslora=False,  # Disable for simplicity
        loftq_config=None,
    )

    return model, tokenizer


def train(
    model,
    tokenizer,
    dataset: Dataset,
    output_dir: Path,
    num_epochs: int = 3,
    batch_size: int = 2,
    learning_rate: float = 2e-4,
    max_steps: int = -1,
):
    """
    Train LoRA adapter using supervised fine-tuning.

    Uses Unsloth's optimized training with gradient checkpointing
    and memory-efficient techniques.
    """
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,  # Effective batch = 2 * 4 = 8
        warmup_steps=10,
        num_train_epochs=num_epochs,
        max_steps=max_steps,  # Override epochs if set
        learning_rate=learning_rate,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="adamw_8bit",  # Memory efficient optimizer
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        save_strategy="epoch",
        save_total_limit=2,  # Keep only 2 checkpoints
        report_to="none",  # Disable wandb/tensorboard
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=2048,
        dataset_num_proc=2,
        packing=False,  # Disable for chat format
        args=training_args,
    )

    print("\n" + "="*80)
    print("STARTING TRAINING")
    print("="*80)

    # Show GPU memory before training
    if torch.cuda.is_available():
        print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        print(f"GPU memory reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

    trainer.train()

    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)

    return trainer


def save_lora(model, tokenizer, output_path: Path, model_name: str):
    """
    Save trained LoRA adapter.

    Saves both:
    - LoRA weights only (small, ~50-200MB)
    - Merged model (optional, larger)
    """
    print(f"\nSaving LoRA adapter to {output_path}")

    # Save LoRA adapter only
    lora_path = output_path / "lora_adapter"
    model.save_pretrained(lora_path)
    tokenizer.save_pretrained(lora_path)

    print(f"✓ LoRA adapter saved to {lora_path}")
    print(f"  Size: ~{sum(f.stat().st_size for f in lora_path.rglob('*') if f.is_file()) / 1e6:.0f} MB")

    # Optionally save merged model (for standalone inference)
    # Uncomment if you want full merged weights:
    # merged_path = output_path / "merged_model"
    # model.save_pretrained_merged(merged_path, tokenizer, save_method="merged_16bit")
    # print(f"✓ Merged model saved to {merged_path}")

    return lora_path


def main():
    parser = argparse.ArgumentParser(
        description="Train LoRA adapter for creative voice capture"
    )
    parser.add_argument(
        '--data',
        type=Path,
        required=True,
        help='Training data (JSONL format from format_training_data.py)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='unsloth/Meta-Llama-3.1-8B-Instruct',
        help='Base model name (default: Llama 3.1 8B Instruct)'
    )
    parser.add_argument(
        '--rank',
        type=int,
        default=16,
        choices=[8, 16, 32, 64],
        help='LoRA rank: 8=fast/small, 16=balanced, 32=high-fidelity (default: 16)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=3,
        help='Number of training epochs (default: 3)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=2,
        help='Training batch size (default: 2)'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=2e-4,
        help='Learning rate (default: 2e-4)'
    )
    parser.add_argument(
        '--max-steps',
        type=int,
        default=-1,
        help='Max training steps (overrides epochs if set)'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('output'),
        help='Output directory (default: ./output)'
    )
    parser.add_argument(
        '--max-seq-length',
        type=int,
        default=2048,
        help='Maximum sequence length (default: 2048)'
    )
    parser.add_argument(
        '--no-4bit',
        action='store_true',
        help='Disable 4-bit quantization (requires more VRAM)'
    )

    args = parser.parse_args()

    # Validate data exists
    if not args.data.exists():
        print(f"ERROR: Training data not found: {args.data}")
        print("Run format_training_data.py first to prepare data")
        return 1

    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)

    # Load training data
    raw_data = load_training_data(args.data)

    if len(raw_data) < 10:
        print(f"WARNING: Only {len(raw_data)} samples. Recommend 20-50 for good results.")
        response = input("Continue anyway? [y/N] ")
        if response.lower() != 'y':
            return 1

    # Setup model
    model, tokenizer = setup_model(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        lora_rank=args.rank,
        load_in_4bit=not args.no_4bit
    )

    # Format data for training
    print("\nFormatting data with chat template...")
    dataset = Dataset.from_list(raw_data)
    dataset = dataset.map(
        lambda x: format_chat_template(x, tokenizer),
        remove_columns=dataset.column_names
    )

    print(f"Dataset ready: {len(dataset)} samples")

    # Train
    trainer = train(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        output_dir=args.output / "checkpoints",
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
    )

    # Save LoRA
    lora_path = save_lora(
        model=trainer.model,
        tokenizer=tokenizer,
        output_path=args.output,
        model_name=args.model
    )

    print(f"\n{'='*80}")
    print("TRAINING PIPELINE COMPLETE")
    print(f"{'='*80}")
    print(f"LoRA adapter: {lora_path}")
    print(f"\nNext steps:")
    print(f"  1. Test inference: python test_inference.py --lora {lora_path}")
    print(f"  2. Compare outputs: python test_inference.py --compare")
    print(f"{'='*80}\n")

    return 0


if __name__ == '__main__':
    exit(main())
