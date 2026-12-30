"""Run one deterministic, paired generation per condition for a fixed retrieval."""
import argparse
import json
from pathlib import Path


def compare(system, questions):
    if not isinstance(questions, list) or not questions or not all(
        isinstance(q, str) and q.strip() for q in questions
    ):
        raise ValueError("Supply a nonempty JSON list of question strings")
    if len(set(questions)) != len(questions):
        raise ValueError("Remove duplicate questions")
    system.model.eval()
    results = []
    for question in questions:
        verses = system.retrieve(question, top_k=3, similarity_threshold=0.3)
        row = {"question": question, "verses": verses, "retrieval_miss": not verses}
        if verses:
            with system.model.disable_adapter():
                row["base"] = system.generate_answer(question, verses, greedy=True)
            row["adapter"] = system.generate_answer(question, verses, greedy=True)
        results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    from rag_lora_system import RAGLoRASystem
    system = RAGLoRASystem()
    if not system.initialize():
        raise SystemExit("Check index and adapter paths")
    results = compare(system, questions)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
