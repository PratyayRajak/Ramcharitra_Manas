# -*- coding: utf-8 -*-
"""
LoRA Fine-tuning Script for Ramcharitmanas
Fine-tunes a small LLM with LoRA on 4GB GPU
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
import json
from pathlib import Path

class LoRATrainer:
    """Fine-tune model with LoRA for Ramcharitmanas"""

    def __init__(
        self,
        model_name: str = "microsoft/phi-2",  # 2.7B model, fits in 4GB with LoRA
        training_data_path: str = "lora_training_data/training_data.json",
        output_dir: str = "lora_model"
    ):
        self.model_name = model_name
        self.training_data_path = Path(training_data_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

    def load_and_prepare_model(self):
        """Load model with 4-bit quantization and prepare for LoRA"""

        print("\n" + "=" * 80)
        print("LOADING MODEL WITH 4-BIT QUANTIZATION")
        print("=" * 80)

        # 4-bit quantization config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )

        # Load model
        print(f"\nLoading {self.model_name}...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        print("Model loaded successfully!")

        # Prepare for LoRA
        print("\nPreparing model for LoRA...")
        self.model = prepare_model_for_kbit_training(self.model)

        # LoRA configuration
        lora_config = LoraConfig(
            r=8,  # LoRA rank
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],  # Which layers to apply LoRA
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )

        # Apply LoRA
        self.model = get_peft_model(self.model, lora_config)
        print("LoRA configuration applied!")

        # Print trainable parameters
        self.model.print_trainable_parameters()

    def load_training_data(self):
        """Load prepared training data"""

        print("\n" + "=" * 80)
        print("LOADING TRAINING DATA")
        print("=" * 80)

        dataset = load_dataset('json', data_files=str(self.training_data_path))
        print(f"\nLoaded {len(dataset['train'])} training examples")

        return dataset['train']

    def format_prompt(self, example):
        """Format prompt for training"""
        if example["input"]:
            prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{example["instruction"]}

### Input:
{example["input"]}

### Response:
{example["output"]}"""
        else:
            prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{example["instruction"]}

### Response:
{example["output"]}"""

        return {"text": prompt}

    def tokenize_function(self, examples):
        """Tokenize the formatted text"""
        result = self.tokenizer(
            examples["text"],
            truncation=True,
            max_length=512,
            padding="max_length"
        )
        result["labels"] = result["input_ids"].copy()
        return result

    def train(self, num_epochs: int = 3, batch_size: int = 4):
        """Train the model with LoRA"""

        print("\n" + "=" * 80)
        print("STARTING LORA FINE-TUNING")
        print("=" * 80)

        # Load data
        dataset = self.load_training_data()

        # Format dataset
        formatted_dataset = dataset.map(
            self.format_prompt,
            remove_columns=dataset.column_names
        )

        # Tokenize
        print("\nTokenizing dataset...")
        tokenized_dataset = formatted_dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=formatted_dataset.column_names
        )

        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            fp16=True,
            save_total_limit=2,
            logging_steps=10,
            save_steps=50,
            warmup_steps=10,
            report_to="none",
            logging_dir=str(self.output_dir / "logs")
        )

        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )

        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator
        )

        # Train!
        print("\nStarting training...")
        print(f"Epochs: {num_epochs}")
        print(f"Batch size: {batch_size}")
        print(f"Total examples: {len(dataset)}")

        trainer.train()

        print("\nTraining complete!")

        # Save model
        print("\nSaving LoRA model...")
        self.model.save_pretrained(self.output_dir / "final_model")
        self.tokenizer.save_pretrained(self.output_dir / "final_model")

        print(f"\nModel saved to: {self.output_dir / 'final_model'}")

        print("\n" + "=" * 80)
        print("TRAINING COMPLETE!")
        print("=" * 80)

def main():
    print("=" * 80)
    print("RAMCHARITMANAS LORA FINE-TUNING")
    print("=" * 80)

    # Check GPU
    if torch.cuda.is_available():
        print(f"\nGPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("\nNo GPU detected - training will be slow on CPU")

    # Initialize trainer
    trainer = LoRATrainer()

    # Load and prepare model
    trainer.load_and_prepare_model()

    # Train
    trainer.train(num_epochs=3, batch_size=2)  # Small batch for 4GB GPU

    print("\n" + "=" * 80)
    print("NEXT STEPS:")
    print("=" * 80)
    print("\n1. Test the fine-tuned model:")
    print("   python rag_lora_system.py")
    print("\n2. The LoRA weights are saved in: lora_model/final_model/")
    print("\n3. Use with RAG system for best results")

if __name__ == "__main__":
    main()
