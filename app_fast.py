# -*- coding: utf-8 -*-
"""
Ramcharitmanas RAG System - Fast Demo Mode (No LoRA)
Ultra-fast demo using only RAG retrieval without LoRA fine-tuning
"""

import gradio as gr
from sentence_transformers import SentenceTransformer
import faiss
import json
from pathlib import Path

# Fast loading - RAG only (no heavy LoRA model)
system_loaded = False
embedding_model = None
index = None
verses = []


def initialize_fast_system():
    """Initialize lightweight RAG system (no LoRA)"""
    global system_loaded, embedding_model, index, verses

    if system_loaded:
        return

    print("Loading fast RAG system...")

    # Load embedding model
    embedding_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

    # Load FAISS index
    index_file = Path("faiss_indices/ramcharitmanas.index")
    metadata_file = Path("faiss_indices/metadata.json")

    index = faiss.read_index(str(index_file))

    with open(metadata_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        verses = data['verses']

    system_loaded = True
    print("Fast system ready!")


def query_fast(question, progress=gr.Progress()):
    """Fast query using RAG only (no LoRA)"""

    if not question or question.strip() == "":
        return "Please enter a question."

    try:
        progress(0.3, desc="Loading system...")
        initialize_fast_system()

        progress(0.6, desc="Searching verses...")

        # Generate query embedding
        query_embedding = embedding_model.encode([question], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)

        # Search
        similarities, indices = index.search(query_embedding, 2)

        progress(0.9, desc="Formatting answer...")

        # Format answer from retrieved verses with English note
        answer_parts = ["**Retrieved verses from Ramcharitmanas (in Devanagari/Hindi):**\n"]

        found_count = 0
        for sim, idx in zip(similarities[0], indices[0]):
            if sim >= 0.3:
                found_count += 1
                answer_parts.append(f"**Verse {found_count}:**")
                answer_parts.append(verses[idx])
                answer_parts.append("")  # Empty line

        if found_count > 0:
            answer_parts.append("\n**Note:** These are the original Sanskrit/Hindi verses. For English translation and explanation, please use the Full Version (app.py) which includes AI-powered translation.")
            answer = "\n".join(answer_parts)
        else:
            answer = "No relevant verses found for this question."

        progress(1.0, desc="Done!")
        return answer

    except Exception as e:
        return f"Error: {str(e)}"


# Example queries
examples = [
    ["What does verse 1 from Balkand say?"],
    ["Tell me about the first doha"],
    ["What is mentioned in the beginning verses?"],
]


# Create Gradio interface
with gr.Blocks(title="Ramcharitmanas Q&A - Fast Demo") as demo:

    gr.Markdown(
        """
        # 🕉️ Ramcharitmanas Question & Answer
        ### ⚡ Fast Demo Mode (RAG Only)

        Ask questions about Ramcharitmanas verses - **Instant responses!**
        """
    )

    # Question input
    question_input = gr.Textbox(
        label="Your Question",
        placeholder="What does verse 1 from Balkand say?",
        lines=2
    )

    # Submit button
    submit_btn = gr.Button("Get Answer", variant="primary", size="lg")

    # Answer output
    answer_output = gr.Textbox(
        label="Answer",
        lines=10,
        interactive=False
    )

    # Example questions
    gr.Examples(
        examples=examples,
        inputs=[question_input],
        label="Example Questions"
    )

    # Connect button to function
    submit_btn.click(
        fn=query_fast,
        inputs=[question_input],
        outputs=[answer_output]
    )

    gr.Markdown(
        """
        ---
        **Note:** This is fast demo mode using only RAG retrieval.
        For AI-generated answers, use the full version: `python app.py`

        **Jai Shri Ram** 🙏
        """
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,
        share=False,
        show_error=True
    )
