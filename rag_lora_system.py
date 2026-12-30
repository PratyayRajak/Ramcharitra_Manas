# -*- coding: utf-8 -*-
"""
RAG + LoRA Inference System for Ramcharitmanas
Combines FAISS retrieval with LoRA fine-tuned model
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from sentence_transformers import SentenceTransformer
import faiss
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime


class RAGLoRASystem:
    """Combined RAG retrieval + LoRA fine-tuned generation"""

    def __init__(
        self,
        lora_model_path: str = "lora_model/final_model",
        base_model_name: str = "microsoft/phi-2",
        faiss_index_path: str = "faiss_indices",
        data_path: str = "data_v1_clean/sample_ramcharitmanas.json",
        embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ):
        self.lora_model_path = Path(lora_model_path)
        self.base_model_name = base_model_name
        self.faiss_index_path = Path(faiss_index_path)
        self.data_path = Path(data_path)
        self.embedding_model_name = embedding_model

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        # Initialize components
        self.model = None
        self.tokenizer = None
        self.embedding_model = None
        self.index = None
        self.verses = []
        self.metadata = []

    def load_lora_model(self):
        """Load LoRA fine-tuned model with 4-bit quantization"""

        print("\n" + "=" * 80)
        print("LOADING LORA FINE-TUNED MODEL")
        print("=" * 80)

        # Check if LoRA model exists
        if not self.lora_model_path.exists():
            print(f"\nERROR: LoRA model not found at {self.lora_model_path}")
            print("Please run train_lora.py first to create the fine-tuned model")
            return False

        # 4-bit quantization config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )

        print(f"\nLoading base model: {self.base_model_name}")

        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )

        # Load LoRA weights
        print(f"Loading LoRA weights from: {self.lora_model_path}")
        self.model = PeftModel.from_pretrained(base_model, str(self.lora_model_path))

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.lora_model_path))
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("LoRA model loaded successfully!")
        return True

    def load_embedding_model(self):
        """Load embedding model for retrieval"""

        print("\n" + "=" * 80)
        print("LOADING EMBEDDING MODEL FOR RETRIEVAL")
        print("=" * 80)

        print(f"\nLoading: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)

        # Move to GPU if available
        if self.device == "cuda":
            self.embedding_model = self.embedding_model.to(self.device)
            print("Embedding model moved to GPU")

        print("Embedding model loaded successfully!")

    def load_faiss_index(self):
        """Load FAISS index and verse data"""

        print("\n" + "=" * 80)
        print("LOADING FAISS INDEX")
        print("=" * 80)

        index_file = self.faiss_index_path / "ramcharitmanas.index"
        metadata_file = self.faiss_index_path / "metadata.json"

        if not index_file.exists() or not metadata_file.exists():
            print(f"\nERROR: FAISS index not found")
            print("Building index from data...")
            return self.build_faiss_index()

        # Load index
        print(f"\nLoading index from: {index_file}")
        self.index = faiss.read_index(str(index_file))

        # Load metadata
        with open(metadata_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.verses = data['verses']
            self.metadata = data['metadata']

        print(f"Loaded {len(self.verses)} verses")
        print("FAISS index loaded successfully!")
        return True

    def build_faiss_index(self):
        """Build FAISS index from data"""

        print("\nBuilding FAISS index...")

        # Load verse data
        if not self.data_path.exists():
            print(f"ERROR: Data file not found at {self.data_path}")
            return False

        with open(self.data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.verses = [item['text'] for item in data]
        self.metadata = data

        # Generate embeddings
        print(f"Generating embeddings for {len(self.verses)} verses...")
        embeddings = self.embedding_model.encode(
            self.verses,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        # Create FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        self.index.add(embeddings)

        # Save index
        self.faiss_index_path.mkdir(exist_ok=True)
        faiss.write_index(self.index, str(self.faiss_index_path / "ramcharitmanas.index"))

        # Save metadata
        with open(self.faiss_index_path / "metadata.json", 'w', encoding='utf-8') as f:
            json.dump({'verses': self.verses, 'metadata': self.metadata}, f, ensure_ascii=False, indent=2)

        print(f"FAISS index built and saved!")
        return True

    def retrieve(self, query: str, top_k: int = 3, similarity_threshold: float = 0.3) -> List[Dict]:
        """Retrieve relevant verses using FAISS"""

        # Generate query embedding
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)

        # Search
        similarities, indices = self.index.search(query_embedding, top_k)

        # Filter by threshold and prepare results
        results = []
        for sim, idx in zip(similarities[0], indices[0]):
            if idx >= 0 and sim >= similarity_threshold:
                results.append({
                    'text': self.verses[idx],
                    'metadata': self.metadata[idx],
                    'similarity': float(sim)
                })

        return results

    def generate_answer(self, query: str, retrieved_verses: List[Dict], *, greedy: bool = False) -> str:
        """Generate answer using LoRA model with retrieved context"""

        if not retrieved_verses:
            return "No relevant verses found for this query."

        # Format context from retrieved verses
        context = "\n\n".join([
            f"[{v['metadata']['kanda']}, {v['metadata']['doha_chaupai']}, Verse {v['metadata']['verse_number']}]\n{v['text']}"
            for v in retrieved_verses
        ])

        # Format prompt
        prompt = f"""Below is an instruction that describes a task, paired with input that provides further context. Write a response that appropriately completes the request.

### Instruction:
Answer the question based on the provided verses from Ramcharitmanas. Provide your response in English, translating the verses and explaining their meaning. Use only the information from these verses.

### Input:
Question: {query}

Relevant Verses:
{context}

### Response:"""

        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            decoding = {"do_sample": False} if greedy else {
                "do_sample": True, "temperature": 0.7, "top_p": 0.9
            }
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=200,
                **decoding,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Decode only generated tokens even if the prompt was truncated.
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def query(self, question: str, top_k: int = 3, similarity_threshold: float = 0.3) -> Dict:
        """Complete RAG + LoRA query pipeline"""

        print("\n" + "=" * 80)
        print(f"QUERY: {question}")
        print("=" * 80)

        # Step 1: Retrieve relevant verses
        print("\n[Step 1] Retrieving relevant verses...")
        retrieved_verses = self.retrieve(question, top_k, similarity_threshold)

        print(f"\nFound {len(retrieved_verses)} relevant verses:")
        for i, verse in enumerate(retrieved_verses, 1):
            meta = verse['metadata']
            print(f"\n{i}. [{meta['kanda']}, {meta['doha_chaupai']}, Verse {meta['verse_number']}]")
            print(f"   Similarity: {verse['similarity']:.3f}")

        # Step 2: Generate answer using LoRA model
        print("\n[Step 2] Generating answer with LoRA model...")
        answer = self.generate_answer(question, retrieved_verses)

        # Prepare result
        result = {
            'question': question,
            'answer': answer,
            'retrieved_verses': retrieved_verses,
            'timestamp': datetime.now().isoformat()
        }

        # Display answer status
        print("\n" + "=" * 80)
        print("ANSWER GENERATED")
        print("=" * 80)
        print(f"Answer length: {len(answer)} characters")
        print("(Answer saved in result - check output file for full text)")
        print("=" * 80)

        return result

    def initialize(self):
        """Initialize all components"""

        print("\n" + "=" * 80)
        print("INITIALIZING RAG + LORA SYSTEM")
        print("=" * 80)

        # Load embedding model for retrieval
        self.load_embedding_model()

        # Load FAISS index
        if not self.load_faiss_index():
            print("\nERROR: Failed to load FAISS index")
            return False

        # Load LoRA model
        if not self.load_lora_model():
            print("\nERROR: Failed to load LoRA model")
            return False

        print("\n" + "=" * 80)
        print("SYSTEM READY!")
        print("=" * 80)

        return True


def main():
    """Demo of RAG + LoRA system"""

    print("=" * 80)
    print("RAMCHARITMANAS RAG + LORA SYSTEM")
    print("=" * 80)

    # Initialize system
    system = RAGLoRASystem()

    if not system.initialize():
        print("\nFailed to initialize system. Please ensure:")
        print("1. Training data exists: data_v1_clean/sample_ramcharitmanas.json")
        print("2. LoRA model trained: Run python train_lora.py")
        return

    # Example queries
    queries = [
        "What does verse 1 from Balkand say?",
        "Tell me about the first doha",
        "What is mentioned in the beginning verses?"
    ]

    print("\n" + "=" * 80)
    print("RUNNING EXAMPLE QUERIES")
    print("=" * 80)

    for query in queries:
        result = system.query(query, top_k=2, similarity_threshold=0.3)
        print("\n" + "-" * 80 + "\n")

    print("\n" + "=" * 80)
    print("DEMO COMPLETE!")
    print("=" * 80)
    print("\nTo use interactively:")
    print("  from rag_lora_system import RAGLoRASystem")
    print("  system = RAGLoRASystem()")
    print("  system.initialize()")
    print("  result = system.query('your question here')")


if __name__ == "__main__":
    main()
