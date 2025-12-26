# -*- coding: utf-8 -*-
"""
Prepare Training Data for LoRA Fine-tuning
Converts Ramcharitmanas verses to Q&A format for training
"""

import json
from pathlib import Path
from typing import List, Dict

class LoRADataPreparator:
    """Prepare training data for LoRA fine-tuning"""

    def __init__(self, data_dir: str = "data_v1_clean", output_dir: str = "lora_training_data"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    def create_qa_pairs(self, verses: List[Dict]) -> List[Dict]:
        """
        Create Q&A pairs from verses for training
        Format for LoRA fine-tuning
        """
        qa_pairs = []

        for verse in verses:
            text = verse['text']
            kanda = verse.get('kanda', 'Unknown')
            verse_num = verse.get('verse_number', '')
            doha_chaupai = verse.get('doha_chaupai', '')

            # Create multiple Q&A pairs per verse

            # 1. About verse content
            qa_pairs.append({
                "instruction": f"What does verse {verse_num} from {kanda} say?",
                "input": "",
                "output": f"[{kanda}, {doha_chaupai}, Verse {verse_num}]\n{text}"
            })

            # 2. About specific content (if Ram is mentioned)
            if "राम" in text or "रामचन्द्र" in text:
                qa_pairs.append({
                    "instruction": "Tell me about Ram from Ramcharitmanas",
                    "input": "",
                    "output": f"According to Ramcharitmanas [{kanda}, Verse {verse_num}]: {text}"
                })

            # 3. Verse explanation format
            qa_pairs.append({
                "instruction": f"Explain the verse from {kanda}",
                "input": text[:100] + "...",
                "output": f"This verse from {kanda} ({doha_chaupai} {verse_num}) states: {text}"
            })

        return qa_pairs

    def format_for_training(self, qa_pairs: List[Dict]) -> List[Dict]:
        """
        Format Q&A pairs for instruction fine-tuning
        Uses Alpaca format
        """
        formatted_data = []

        for qa in qa_pairs:
            # Format: instruction + input + output
            formatted_data.append({
                "instruction": qa["instruction"],
                "input": qa["input"],
                "output": qa["output"]
            })

        return formatted_data

    def prepare_from_file(self, data_file: str = "sample_ramcharitmanas.json"):
        """Main function to prepare training data"""

        print("=" * 80)
        print("PREPARING LORA TRAINING DATA")
        print("=" * 80)

        # Load verses
        data_path = self.data_dir / data_file
        print(f"\nLoading data from: {data_path}")

        with open(data_path, 'r', encoding='utf-8') as f:
            verses = json.load(f)

        print(f"Loaded {len(verses)} verses")

        # Create Q&A pairs
        print("\nGenerating Q&A pairs...")
        qa_pairs = self.create_qa_pairs(verses)
        print(f"Created {len(qa_pairs)} training examples")

        # Format for training
        print("\nFormatting for LoRA training...")
        training_data = self.format_for_training(qa_pairs)

        # Save training data
        output_file = self.output_dir / "training_data.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(training_data, f, ensure_ascii=False, indent=2)

        print(f"\nSaved training data to: {output_file}")
        print(f"Total training examples: {len(training_data)}")

        # Save stats
        stats = {
            'total_verses': len(verses),
            'total_qa_pairs': len(qa_pairs),
            'source_file': data_file,
            'output_file': str(output_file)
        }

        stats_file = self.output_dir / "data_stats.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)

        print("\n" + "=" * 80)
        print("DATA PREPARATION COMPLETE")
        print("=" * 80)
        print(f"\nFiles created:")
        print(f"  - {output_file}")
        print(f"  - {stats_file}")

        return training_data

if __name__ == "__main__":
    preparator = LoRADataPreparator()

    # Prepare training data from sample
    training_data = preparator.prepare_from_file("sample_ramcharitmanas.json")

    # Show sample
    print("\n" + "=" * 80)
    print("SAMPLE TRAINING EXAMPLE:")
    print("=" * 80)
    if training_data:
        sample = training_data[0]
        print(f"\nInstruction: {sample['instruction']}")
        print(f"Input: {sample['input']}")
        print(f"Output: {sample['output'][:200]}...")
