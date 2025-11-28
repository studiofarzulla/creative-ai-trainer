# Creative AI Trainer

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: Research Concept](https://img.shields.io/badge/Status-Research%20Concept-orange.svg)]()
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)]()

**Conversational AI personalization for creatives.** Upload your work, discuss your style with an AI, approve generated samples—get a custom LoRA adapter that captures your creative voice.

**No code. No ML expertise. Just conversation.**

---

## The Problem

Current AI tools for creatives fall into two camps:

- **Corporate services** (ChatGPT, Claude): No personalization, generic output
- **Technical solutions** (LoRA training): Requires ML expertise, inaccessible to artists

**Result**: Creatives view AI as a replacement threat rather than a personalized creative tool.

## The Solution

**Conversational fine-tuning workflow:**

1. Upload your creative work (poetry, prose, essays)
2. Discuss your style with the AI ("too formal," "needs more dark humor")
3. Review AI-generated samples, approve what "sounds like you"
4. Click "Train My Model" → automatic LoRA fine-tuning
5. Get a personalized AI assistant that writes in YOUR voice

**Complete privacy**: Your work never leaves your computer. Runs entirely on local infrastructure.

---

## How It Works

### The Core Insight

After extended creative discussion (2+ hours), LLMs demonstrate surprising ability to capture individual creative voices—generating text that matches personal style, vocabulary, and philosophical framework.

**What's happening mathematically:**

In-context learning temporarily reweights LLM probability distributions based on conversational patterns. LoRA fine-tuning makes this reweighting permanent.

```
Standard LLM generation:
P(next_token | context) = softmax(W * hidden_state)

After creative discussion:
P(next_token | context + your_patterns) =
  softmax(W * hidden_state + λ * voice_alignment)
```

Where `voice_alignment` captures:
- Vocabulary preferences
- Emotional register
- Structural patterns
- Thematic frameworks

**The innovation**: Convert ephemeral in-context learning into permanent LoRA adapters through conversational interaction.

### Architecture

```
┌────────────────────────────────────┐
│  Web Interface (Flask)             │
│  - Upload creative work            │
│  - Chat about style                │
│  - Review/approve samples          │
└─────────────────┬──────────────────┘
                  ↓
┌────────────────────────────────────┐
│  Local LLM (Ollama / LM Studio)    │
│  - Runs on your hardware           │
│  - Privacy: data never leaves      │
└─────────────────┬──────────────────┘
                  ↓
┌────────────────────────────────────┐
│  Training Pipeline (Unsloth)       │
│  - Auto-convert conversation       │
│  - LoRA fine-tune (10-30 min)     │
│  - Consumer GPU compatible         │
└─────────────────┬──────────────────┘
                  ↓
┌────────────────────────────────────┐
│  Personal LoRA (~50MB)             │
│  - Captures creative voice         │
│  - Load instantly                  │
│  - Multiple LoRAs per base model   │
└────────────────────────────────────┘
```

---

## Features

### For Creatives
- **Zero coding required** - Upload files and chat naturally
- **Complete privacy** - Local execution, your data stays yours
- **True ownership** - Your LoRA, your data, your creative voice
- **Multiple voices** - Different LoRAs for different styles/moods
- **Continuous generation** - Generate 100 variations overnight, curate in morning

### For Researchers
- **Novel methodology** - First system combining in-context learning + LoRA for creative voice capture
- **HCI contribution** - Non-technical users successfully creating fine-tuned models
- **Anxiety reduction** - Measuring creative anxiety before/after AI personalization
- **Voice fidelity metrics** - Quantifying creative voice distance via embeddings

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Install local LLM (Ollama)
curl https://ollama.ai/install.sh | sh
ollama pull llama3

# Run application
python app.py

# Open browser
open http://localhost:5000
```

### Basic Workflow

**1. Upload creative work**
```
Upload → System analyzes your style
```

**2. Discuss your voice**
```
AI: "I notice themes of isolation and dark humor..."
You: "Yes, but you're missing the colloquial vocabulary I use"
```

**3. Generate and review samples**
```
AI generates 10 samples
You mark: ✓✓ "EXACTLY my style"
          ✓  "Pretty good"
          ✗  "Too formal, not me"
```

**4. Train your LoRA**
```
Click "Train My Model"
→ Automatic LoRA fine-tuning (10-30 minutes)
→ Download your personal creative assistant
```

**5. Use personalized model**
```python
from lora_loader import load_model_with_lora

model = load_model_with_lora(
    base="llama3-8b",
    lora="my_creative_voice.safetensors"
)

# Generates text in YOUR voice
output = model.generate("Write about technology anxiety")
```

---

## Technical Details

### Why LoRA?

**LoRA (Low-Rank Adaptation) advantages:**
- Small file size: 50-200MB vs 8GB full model
- Fast training: Minutes, not hours
- Consumer GPU compatible: 8GB VRAM sufficient
- Multiple LoRAs per base model: Switch voices instantly
- No catastrophic forgetting

**Example:**
```
Base model: Llama 3 8B (8GB)
+ LoRA: formal_poetry.safetensors (50MB)
+ LoRA: experimental_prose.safetensors (50MB)
+ LoRA: philosophical_essays.safetensors (50MB)

Total: 8.15GB, 3 distinct creative voices
```

### Training Pipeline

Simplified implementation:

```python
# 1. User discusses creative work (1-2 hours)
conversation = [
    {"role": "user", "content": "[uploads poetry]"},
    {"role": "assistant", "content": "I see themes of..."},
    {"role": "user", "content": "Yes, but missing dark humor"},
]

# 2. Generate samples, user approves
approved_samples = [
    {
        "prompt": "Write about AI anxiety",
        "output": "[generated poem]",
        "rating": "exact_match"
    },
]

# 3. Auto-convert to training format
training_data = format_for_lora(approved_samples)

# 4. Fast LoRA training
from unsloth import FastLanguageModel

model = FastLanguageModel.from_pretrained("llama3-8b")
model = train_lora(model, training_data, rank=16, epochs=3)

# 5. Save personalized adapter
model.save_lora("my_creative_voice.safetensors")
```

### Hardware Requirements

**Minimum (CPU-only):**
- 16GB RAM
- 100GB storage
- Training time: 30-60 minutes

**Recommended (consumer GPU):**
- 16GB+ RAM
- GPU with 8GB+ VRAM (RTX 3070, 4060 Ti)
- 100GB storage
- Training time: 5-15 minutes

**Ideal (enthusiast):**
- 32GB+ RAM
- GPU with 16GB+ VRAM (RTX 4080, 4090)
- 200GB storage
- Training time: 2-5 minutes

---

## Research Questions

### Technical
1. How many examples capture creative voice? (Hypothesis: 20-50)
2. Does LoRA rank affect voice fidelity? (Test: rank 8 vs 16 vs 32)
3. Can we measure "creative voice distance"? (Embedding similarity metrics)

### Human-Centered
1. Can non-technical users successfully create LoRAs? (Target: 80%+ success)
2. Does personalization reduce AI anxiety? (Pre/post surveys)
3. Does creative output increase? (Measure: works per week before/after)
4. Do outputs feel "authentically mine"? (Qualitative interviews)

---

## Project Structure

```
creative-ai-trainer/
├── app.py                    # Flask web application
├── src/
│   ├── conversation.py       # Chat interface with local LLM
│   ├── sample_generator.py   # Generate creative samples
│   ├── training_pipeline.py  # Automatic LoRA training
│   └── lora_loader.py        # Load base + LoRA for inference
├── templates/
│   ├── upload.html           # File upload interface
│   ├── chat.html             # Discussion interface
│   └── review.html           # Sample approval UI
├── docs/
│   ├── user-guide.md         # Non-technical usage
│   ├── research-findings.md  # Results and metrics
│   └── technical-details.md  # Implementation specifics
├── examples/
│   ├── poetry/               # Example poetry LoRAs
│   └── prose/                # Example prose LoRAs
└── README.md
```

---

## Why This Matters

### Democratization
Makes AI personalization accessible to everyone, not just ML engineers. Challenges the "only big tech can build AI" narrative.

### Data Ownership
Creative work never uploaded to corporate servers. True ownership: your data, your model, your voice.

### Anxiety Reduction
Shifts perspective from "AI will replace me" (fear) to "AI extends my voice" (empowerment).

### Creative Acceleration
Generate 100 variations overnight, curate the best paths in the morning. Faster exploration without sacrificing quality.

---

## Ethical Considerations

**Positive:**
- Empowers individual creatives vs corporate AI
- Free, open-source, runs locally
- Complete user control over data and models

**Challenges:**
- Could easy generation devalue creative work? (Counterargument: Photography didn't eliminate painting)
- Ownership ambiguity: If AI generates from your patterns, is it "yours"? (Yes, legally and ethically)
- Potential misuse: Training on others' work? (Require proof of ownership/consent)

---

## Development Roadmap

### Phase 1: Proof of Concept (Current)
- [x] Basic Flask app with file upload
- [x] Local LLM integration
- [x] Approve/reject interface design
- [ ] Automatic LoRA training integration

### Phase 2: User Testing (Q1 2026)
- [ ] Recruit 20-50 creative professionals
- [ ] Collect voice recognition accuracy data
- [ ] Pre/post anxiety surveys
- [ ] Qualitative interviews on ownership

### Phase 3: Publication (Q2 2026)
- [ ] Draft paper for ACM CHI
- [ ] Analyze quantitative + qualitative results
- [ ] Public release with full documentation

---

## Status

**Current**: Research concept with preliminary architecture
**Built**: October 2025
**Next Steps**: Implement training pipeline, begin user testing

This repository documents the conceptual framework. Implementation in progress.

---

## License

MIT License - See [LICENSE](LICENSE) for details.

---

## Acknowledgments

- **Unsloth**: Fast LoRA training framework
- **Ollama**: Local LLM infrastructure
- **HuggingFace**: Transformers ecosystem
- Creative professionals who will help test and validate

---

**Built**: October 2025
**Concept**: Conversational fine-tuning for creative AI democratization
