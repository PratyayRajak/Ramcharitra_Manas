# -*- coding: utf-8 -*-
"""
Ramcharitmanas RAG + LoRA System - Web UI
Simple Gradio interface for showcasing the project
"""

import gradio as gr
from rag_lora_system import RAGLoRASystem
import json
from datetime import datetime

# System will be loaded lazily (on first query)
system = None


def initialize_system():
    """Initialize system on first use"""
    global system
    if system is None:
        print("Loading system for first time...")
        system = RAGLoRASystem()
        if not system.initialize():
            raise Exception("System initialization failed!")
    return system


def query_ramcharitmanas(question, progress=gr.Progress()):
    """Query the RAG + LoRA system"""

    if not question or question.strip() == "":
        return "Please enter a question."

    try:
        # Show loading progress
        progress(0.1, desc="Initializing system...")

        # Initialize system on first use
        sys = initialize_system()

        progress(0.5, desc="Processing your question...")

        # Run query with default parameters
        result = sys.query(
            question.strip(),
            top_k=2,
            similarity_threshold=0.3
        )

        progress(1.0, desc="Done!")

        # Return just the answer
        return result['answer']

    except Exception as e:
        return f"Error: {str(e)}"


# Example queries
examples = [
    ["What does verse 1 from Balkand say?"],
    ["Tell me about the first doha"],
    ["What is mentioned in the beginning verses?"],
]


# Create Gradio interface
with gr.Blocks(title="Ramcharitmanas Q&A") as demo:

    gr.Markdown(
        """
        # 🕉️ Ramcharitmanas Question & Answer

        Ask questions about Ramcharitmanas verses - **Get answers in English**
        (AI-powered translation and explanation)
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
        fn=query_ramcharitmanas,
        inputs=[question_input],
        outputs=[answer_output]
    )

    gr.Markdown("**Jai Shri Ram** 🙏")


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True
    )
