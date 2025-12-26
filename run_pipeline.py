# -*- coding: utf-8 -*-
"""
Complete RAG + LoRA Pipeline Runner
Executes all steps: data preparation -> training -> inference
"""

import sys
import subprocess
from pathlib import Path
import torch


def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80 + "\n")


def check_gpu():
    """Check GPU availability"""
    print_header("CHECKING GPU")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"CUDA Version: {torch.version.cuda}")
        return True
    else:
        print("No GPU detected - training will be very slow on CPU")
        response = input("\nContinue anyway? (y/n): ")
        return response.lower() == 'y'


def check_files():
    """Check if required files exist"""
    print_header("CHECKING FILES")

    required_files = [
        "data_v1_clean/sample_ramcharitmanas.json",
        "prepare_lora_data.py",
        "train_lora.py",
        "rag_lora_system.py"
    ]

    all_exist = True
    for file_path in required_files:
        path = Path(file_path)
        if path.exists():
            print(f"[OK] {file_path}")
        else:
            print(f"[MISSING] {file_path}")
            all_exist = False

    return all_exist


def run_step(script_name, description):
    """Run a Python script"""
    print_header(description)

    print(f"Running: python {script_name}")
    print("This may take a while...\n")

    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False,
            text=True
        )
        print(f"\n[SUCCESS] {description} completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] {description} failed!")
        print(f"Error: {e}")
        return False
    except KeyboardInterrupt:
        print(f"\n[CANCELLED] {description} was interrupted by user")
        return False


def main():
    """Run complete pipeline"""

    print_header("RAMCHARITMANAS RAG + LORA PIPELINE")

    print("This script will:")
    print("1. Prepare training data (Q&A format)")
    print("2. Fine-tune Phi-2 model with LoRA")
    print("3. Run RAG + LoRA inference demo")
    print("\nNote: Step 2 (training) may take 30-60 minutes on a 4GB GPU")

    # Check GPU
    if not check_gpu():
        print("\nExiting...")
        return

    # Check files
    if not check_files():
        print("\n[ERROR] Missing required files. Please ensure all files are present.")
        return

    # Confirm
    print("\n" + "-" * 80)
    response = input("\nReady to start? (y/n): ")
    if response.lower() != 'y':
        print("Exiting...")
        return

    # Step 1: Prepare training data
    if not run_step("prepare_lora_data.py", "STEP 1: PREPARING TRAINING DATA"):
        print("\nPipeline stopped due to error in Step 1")
        return

    # Check if training data was created
    if not Path("lora_training_data/training_data.json").exists():
        print("\n[ERROR] Training data not created. Check prepare_lora_data.py output.")
        return

    # Step 2: Train LoRA model
    print("\n" + "-" * 80)
    print("IMPORTANT: Training will now begin. This may take 30-60 minutes.")
    print("You can monitor GPU usage with: nvidia-smi")
    response = input("\nContinue with training? (y/n): ")
    if response.lower() != 'y':
        print("\nSkipping training. You can run it later with: python train_lora.py")
        print("Jumping to Step 3...")
    else:
        if not run_step("train_lora.py", "STEP 2: TRAINING LORA MODEL"):
            print("\nPipeline stopped due to error in Step 2")
            return

    # Check if model was trained
    if not Path("lora_model/final_model").exists():
        print("\n[ERROR] LoRA model not found. Please run training first.")
        print("Run: python train_lora.py")
        return

    # Step 3: Run inference
    if not run_step("rag_lora_system.py", "STEP 3: RUNNING RAG + LORA INFERENCE"):
        print("\nPipeline stopped due to error in Step 3")
        return

    # Success!
    print_header("PIPELINE COMPLETE!")

    print("All steps completed successfully!")
    print("\nYour RAG + LoRA system is ready to use!")
    print("\nNext steps:")
    print("1. Test with custom queries:")
    print("   python -c \"from rag_lora_system import RAGLoRASystem; s = RAGLoRASystem(); s.initialize(); s.query('your question')\"")
    print("\n2. Fine-tune with more data:")
    print("   - Add more verses to data_v1_clean/sample_ramcharitmanas.json")
    print("   - Re-run: python prepare_lora_data.py")
    print("   - Re-train: python train_lora.py")
    print("\n3. Files created:")
    print("   - lora_training_data/training_data.json (Q&A dataset)")
    print("   - lora_model/final_model/ (fine-tuned model)")
    print("   - faiss_indices/ (vector database)")


if __name__ == "__main__":
    main()
