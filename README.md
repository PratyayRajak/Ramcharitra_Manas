# Ramcharitmanas RAG + LoRA System

A research prototype for Retrieval Augmented Generation (RAG) system with LoRA fine-tuning for querying Ramcharitmanas text.

## Paired adapter evaluation

Does the LoRA adapter improve answers when both conditions use exactly the same verses?

Run the offline harness check with `python -m unittest test_compare_adapter`. For real inference, supply the trained adapter, matching FAISS index, base weights and a JSON list of held-out questions. Use `python compare_adapter.py questions.json paired.json`. The runner retrieves once per question and uses the same quantized base, tokenizer, prompt and greedy decoding. The first pass disables the adapter. The second enables it.

Start with a JSON list such as `["Which verse supports this interpretation?", "What does the passage leave unspecified?"]`. Replace these examples with grounded, independently annotated questions before evaluation. Group paraphrases together and exclude training questions. Include unanswerable controls.

Have a reviewer shuffle and blind the paired answers before rating correctness, evidence support and appropriate refusal. Report retrieval misses separately and include ties. Check the 512-token input limit for truncation. The harness has been tested with a fake model. A trained-model comparison is pending.

## Features

- **RAG + LoRA**: Combines semantic retrieval with fine-tuned language model
- **4GB GPU Optimized**: Uses 4-bit quantization to fit in limited VRAM
- **Strict Retrieval**: Similarity threshold filtering to filter weak matches
- **Evidence**: The prompt includes verse identifiers. Check generated citations manually.
- **GPU Support**: Automatic GPU acceleration for embeddings and inference
- **Full Pipeline**: Data preparation -> Training -> Inference
- **Immutable Data**: Version-controlled, clean data pipeline

## Project Structure

```
pratyay/
├── main.py                      # Core RAG system with FAISS retrieval
├── data_preparation.py          # Data cleaning and validation
├── prepare_lora_data.py         # Convert verses to Q&A training format
├── train_lora.py                # LoRA fine-tuning script (Phi-2 model)
├── rag_lora_system.py           # Combined RAG + LoRA inference
├── run_pipeline.py              # Complete pipeline runner
├── requirements.txt             # Python dependencies
├── .env                         # Environment configuration
├── .gitignore                   # Git ignore rules
├── README.md                    # This file
├── DESIGN_NOTES.md              # Technical documentation
├── data_v1_clean/               # Clean, immutable verse data
├── lora_training_data/          # Q&A format training data
├── lora_model/                  # Fine-tuned model weights
├── faiss_indices/               # Vector database indices
├── query_logs/                  # Query and response logs
└── prompts/                     # Versioned system prompts
```

## Installation

### 1. Clone or Navigate to Project

```bash
git clone https://github.com/PratyayRajak/Ramcharitra_Manas.git
cd Ramcharitra_Manas
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

**Required for RAG + LoRA:**
```bash
# Install PyTorch with CUDA support (required for 4-bit quantization)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install transformers and LoRA dependencies
pip install transformers peft accelerate bitsandbytes

# Install RAG dependencies
pip install sentence-transformers faiss-cpu datasets trl

# Install utilities
pip install python-dotenv numpy pandas
```

Note: On Windows, FAISS-GPU is not available, so we use faiss-cpu. GPU is still used for embeddings and model inference.

## Quick Start

### 🌐 Web UI (Recommended for Showcase)

Launch the interactive web interface:

**Windows:**
```bash
launch_ui.bat
```

**Or manually:**
```bash
python app.py
```

Then open your browser to: **http://127.0.0.1:7860**

Features:
- Beautiful web interface powered by Gradio
- Real-time query and response
- Shows retrieved verses with similarity scores
- Adjustable parameters (Top-K, Similarity threshold)
- Example questions included

### 🔧 Complete Pipeline (For Training)

Run the complete RAG + LoRA pipeline:

```bash
python run_pipeline.py
```

This will:
1. Prepare training data (convert verses to Q&A format)
2. Fine-tune Phi-2 model with LoRA (30-60 minutes on 4GB GPU)
3. Run RAG + LoRA inference demo

### Step-by-Step Execution

If you prefer to run each step manually:

**Step 1: Prepare Training Data**
```bash
python prepare_lora_data.py
```

**Step 2: Train LoRA Model** (takes 30-60 minutes)
```bash
python train_lora.py
```

**Step 3: Run Inference**
```bash
python rag_lora_system.py
```

### Quick Test (After Training)

```python
from rag_lora_system import RAGLoRASystem

# Initialize system
system = RAGLoRASystem()
system.initialize()

# Query
result = system.query("What does verse 1 from Balkand say?")
print(result['answer'])
```

## Usage

### 1. Prepare Your Data

Create a JSON file with your Ramcharitmanas verses:

```json
[
  {
    "text": "श्रीरामचन्द्र कृपालु भजु मन...",
    "verse_number": "1",
    "kanda": "Balkand",
    "doha_chaupai": "Doha",
    "source": "Ramcharitmanas"
  }
]
```

Or use the data preparation script:

```python
from data_preparation import RamcharitmanasDataPreparator

preparator = RamcharitmanasDataPreparator()
preparator.prepare_from_raw('raw_data.json', 'ramcharitmanas_clean.json')
```

### 2. Build Index

```python
from main import RamcharitmanasRAG

rag = RamcharitmanasRAG()
rag.load_data("ramcharitmanas_clean.json")
rag.build_index()
rag.save_index(version="v1")
```

### 3. Query the System

```python
response = rag.generate_answer("राम के जन्म के बारे में क्या लिखा है?")
print(response['answer'])
print(f"Citations: {response['citations']}")
```

## Best Practices Implemented

### 1. Never Start With Fine-Tuning
- Uses RAG for grounded responses
- Easier to debug and update
- No hallucination risk

### 2. Data Quality > Model Size
- One verse = one chunk
- No mixed verses
- Duplicate detection
- Metadata validation

### 3. Don't Trust the Model
- Forces citations
- Context-only answers
- "Not mentioned" responses enabled

### 4. Immutable Metadata
- Versioned data (data_v1_clean/)
- No random edits
- Reproducible experiments

### 5. Prompt as Part of Model
- Versioned prompts (prompts/)
- Separate configuration
- Tracked changes

### 6. Strict RAG Retrieval
- Top-K = 3 (configurable)
- Similarity threshold = 0.3
- Filters irrelevant chunks

### 7. Never Mix Knowledge Sources
- One corpus per database
- Clear source attribution
- No context confusion

### 8. Log Everything
- Query tracking
- Retrieved chunks
- Similarity scores
- Full responses

### 9. Ethical Disclaimer
- Academic context
- Interpretation warnings
- Source transparency

### 10. Test with Trick Questions
- Out-of-context queries
- Modern topic checks
- Comparative questions

## GPU Support

The system automatically detects and uses GPU if available:

```python
# Check GPU status
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU name: {torch.cuda.get_device_name(0)}")
```

For optimal performance:
- Install `faiss-gpu` instead of `faiss-cpu`
- Install PyTorch with CUDA support
- Ensure NVIDIA drivers are updated

## Configuration

Edit `.env` file:

```bash
# API Key
ANTHROPIC_API_KEY=your_key_here

# GPU Settings
CUDA_VISIBLE_DEVICES=0

# Retrieval Settings
TOP_K=3
SIMILARITY_THRESHOLD=0.3
```

Or configure programmatically:

```python
rag = RamcharitmanasRAG()
rag.top_k = 5
rag.similarity_threshold = 0.4
```

## Logging

All queries are logged to `query_logs/`:

```json
{
  "timestamp": "2025-12-26T10:30:00",
  "user_query": "राम के बारे में...",
  "retrieved_chunks": [...],
  "final_answer": "...",
  "citations": ["1", "2"],
  "similarity_scores": [0.85, 0.72]
}
```

## Troubleshooting

### API Key Issues
```
Error: API key not found
Solution: Set ANTHROPIC_API_KEY in .env file
```

### GPU Not Detected
```
Using device: cpu
Solution:
1. Check NVIDIA drivers
2. Install CUDA toolkit
3. Install faiss-gpu and torch with CUDA
```

### Import Errors
```
ModuleNotFoundError: No module named 'sentence_transformers'
Solution: pip install -r requirements.txt
```

### Data Not Found
```
FileNotFoundError: Data file not found
Solution: Run python data_preparation.py first
```

## Advanced Usage

### Custom Embedding Model

```python
rag = RamcharitmanasRAG(
    model_name="sentence-transformers/LaBSE"  # Multilingual model
)
```

### Batch Queries

```python
questions = [
    "राम के जन्म के बारे में...",
    "सीता स्वयंवर की कहानी...",
]

for q in questions:
    response = rag.generate_answer(q)
    print(f"Q: {q}\nA: {response['answer']}\n")
```

### Custom Prompt

Edit `prompts/system_prompt_v1.txt`:

```
You are a scholarly assistant...
[Your custom instructions]

Context:
{context}

Question: {question}
```

## Future Enhancements

- [ ] Voice interface
- [ ] Mobile app
- [ ] Multi-language support (English translations)
- [ ] Commentary integration
- [ ] Comparative analysis with other texts
- [ ] Fine-tuning experiments (optional)

## License

Educational/Research use only. Respect the sacred nature of the text.

## Contributing

This is a project for learning and research. Feel free to adapt for your needs.

## Acknowledgments

- Ramcharitmanas by Goswami Tulsidas
- Anthropic Claude API
- Sentence Transformers
- FAISS by Meta AI

## Support

For questions or issues:
1. Check the troubleshooting section
2. Review query logs
3. Test with sample data first
4. Verify API key and GPU setup

---

**Jai Shri Ram**
