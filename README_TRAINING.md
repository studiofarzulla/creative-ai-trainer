# LoRA Training Pipeline

Quick start guide for training a creative voice LoRA adapter using Unsloth.

## Prerequisites

**Docker setup (ROCm 7.0.1):**
```bash
# Pull ROCm PyTorch image
docker pull rocm/pytorch:rocm7.0_ubuntu24.04_py3.12_pytorch_release_2.7.1

# Run container with GPU access and mount project directory
docker run -it --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  -v $(pwd):/workspace \
  -w /workspace \
  rocm/pytorch:rocm7.0_ubuntu24.04_py3.12_pytorch_release_2.7.1
```

**Inside container, install dependencies:**
```bash
# Install Unsloth from AMD ROCm fork
git clone https://github.com/billishyahao/unsloth.git
cd unsloth && git checkout billhe/rocm && pip install .
pip install unsloth_zoo

# Install ROCm bitsandbytes
git clone --recurse https://github.com/ROCm/bitsandbytes
cd bitsandbytes && git checkout rocm_enabled_multi_backend
pip install -r requirements-dev.txt
cmake -DCOMPUTE_BACKEND=hip -S . && make -j && pip install .

# Install training dependencies
pip install trl datasets transformers accelerate
```

## Training Workflow

### 1. Prepare Training Data

Create a JSON file with your approved creative samples:

```json
{
  "samples": [
    {
      "prompt": "Write a poem about technology anxiety",
      "output": "The server hums its lullaby\nwhile i scroll through borrowed lives...",
      "rating": "exact_match"
    },
    {
      "prompt": "Describe creative burnout",
      "output": "It starts with the cursor blinking\nin an empty document...",
      "rating": "good"
    }
  ]
}
```

**Rating scale:**
- `exact_match`: Perfect voice capture
- `good`: Strong alignment, minor deviations
- `acceptable`: Usable but not ideal

### 2. Format Data for Training

```bash
python format_training_data.py \
  approved_samples.json \
  --output training_data.jsonl \
  --min-rating good \
  --show-sample
```

**Arguments:**
- `--min-rating`: Filter samples by quality (`exact_match` | `good` | `acceptable`)
- `--show-sample`: Preview first sample to verify formatting
- `--system-prompt`: Optional custom system prompt

### 3. Train LoRA Adapter

```bash
python train_lora.py \
  --data training_data.jsonl \
  --model unsloth/Meta-Llama-3.1-8B-Instruct \
  --rank 16 \
  --epochs 3 \
  --output output/
```

**Key parameters:**

**`--rank`** (LoRA rank):
- `8`: Fast, small (~30MB), lower fidelity
- `16`: **Recommended balance** (~50-80MB)
- `32`: High fidelity (~100-150MB), slower
- `64`: Maximum capacity (~200MB), use for complex voices

**`--epochs`** (training iterations):
- `3`: Default, good starting point
- `5-10`: Use with larger datasets (50+ samples)
- Watch for overfitting if loss plateaus

**`--batch-size`**:
- `2`: Default (works on 16GB VRAM)
- `1`: If OOM errors occur
- `4`: If you have 24GB+ VRAM

**`--learning-rate`**:
- `2e-4`: Default (standard for LoRA)
- `1e-4`: If training is unstable
- `5e-4`: For faster convergence (risky)

**Training time estimates:**
- 20 samples, rank 16, 3 epochs: ~5-10 minutes (16GB VRAM)
- 50 samples, rank 32, 5 epochs: ~15-30 minutes (16GB VRAM)

### 4. Test Inference

**Generate single output:**
```bash
python test_inference.py \
  --lora output/lora_adapter \
  --prompt "Write about AI and human creativity" \
  --temperature 0.7
```

**Compare base vs LoRA:**
```bash
python test_inference.py \
  --lora output/lora_adapter \
  --compare \
  --output comparison_results.json
```

This generates outputs from both base model and LoRA model for side-by-side evaluation.

**Batch generation:**
```bash
# Create prompts.json
echo '{"prompts": ["prompt 1", "prompt 2", "prompt 3"]}' > prompts.json

python test_inference.py \
  --lora output/lora_adapter \
  --prompts-file prompts.json \
  --output batch_results.json
```

## Evaluation & Iteration

### Qualitative Assessment

Ask yourself:
1. **Voice fidelity**: Does it sound like me?
2. **Consistency**: Is the style coherent across different prompts?
3. **Creativity**: Does it maintain creative depth or become formulaic?

### If Results Are Poor

**Not enough voice capture:**
- ✓ Increase `--rank` (16 → 32)
- ✓ Add more training samples (aim for 30-50)
- ✓ Train longer (`--epochs 5`)
- ✓ Use only `exact_match` samples (`--min-rating exact_match`)

**Overfitting (too repetitive):**
- ✓ Decrease `--rank` (32 → 16)
- ✓ Reduce `--epochs` (5 → 3)
- ✓ Add more diverse training samples
- ✓ Lower `--learning-rate` (2e-4 → 1e-4)

**Inconsistent outputs:**
- ✓ More training samples with consistent style
- ✓ Curate samples more carefully (remove outliers)
- ✓ Train longer with stable learning rate

## Advanced: Sample Efficiency Experiment

Test minimum samples needed for voice capture:

```bash
# Train with different dataset sizes
for n in 10 20 30 50; do
  head -n $n training_data.jsonl > subset_${n}.jsonl

  python train_lora.py \
    --data subset_${n}.jsonl \
    --rank 16 \
    --output output/exp_${n}samples/
done

# Compare results
for n in 10 20 30 50; do
  python test_inference.py \
    --lora output/exp_${n}samples/lora_adapter \
    --compare \
    --output comparison_${n}samples.json
done
```

Analyze where voice capture quality plateaus (hypothesis: 20-30 samples).

## File Structure

```
creative-ai-trainer/
├── approved_samples.json        # Your curated creative samples
├── training_data.jsonl          # Formatted for training
├── output/
│   ├── lora_adapter/            # Trained LoRA weights (~50-200MB)
│   │   ├── adapter_config.json
│   │   └── adapter_model.safetensors
│   └── checkpoints/             # Training checkpoints
├── comparison_results.json      # Base vs LoRA outputs
└── scripts/
    ├── format_training_data.py
    ├── train_lora.py
    └── test_inference.py
```

## Troubleshooting

**OOM (Out of Memory) errors:**
```bash
# Reduce batch size
python train_lora.py --data data.jsonl --batch-size 1

# Enable 4-bit quantization (enabled by default)
# Or use smaller model
python train_lora.py --model unsloth/Meta-Llama-3.1-8B-Instruct
```

**Slow training:**
```bash
# Reduce max sequence length if samples are short
python train_lora.py --data data.jsonl --max-seq-length 1024

# Use lower rank
python train_lora.py --data data.jsonl --rank 8
```

**LoRA doesn't capture voice:**
- Verify training data quality (run with `--show-sample`)
- Ensure 20+ samples minimum
- Try higher rank (16 → 32)
- Train longer (3 → 5 epochs)

## Research Questions for PhD Apps

1. **Sample efficiency**: How few examples achieve acceptable voice fidelity?
2. **Rank selection**: Does higher rank correlate with better voice capture?
3. **Voice distance metric**: Can embedding similarity quantify "sounds like me"?
4. **Generalization**: Do LoRAs trained on poetry transfer to prose?

## Next Steps

After proving the core hypothesis works:

1. **Build conversational interface** (Flask app for upload → chat → approve workflow)
2. **Automated quality metrics** (embedding similarity, perplexity)
3. **User study** (20-50 creatives test the full pipeline)
4. **Anxiety reduction measurement** (pre/post surveys)

---

**Timeline for PoC:**
- Format data: 10 minutes
- Train LoRA: 10-30 minutes
- Test inference: 5-10 minutes
- **Total: ~1 hour** for working proof of concept

Good luck! 🚀
