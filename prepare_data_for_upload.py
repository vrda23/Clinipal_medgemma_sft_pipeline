"""
Data Preparation Script for Vast.ai Upload

This script prepares the SFT dataset and training files for upload to Vast.ai.
It creates a zip archive containing:
- Training script
- Requirements
- Setup script
- Dataset files

Usage:
    python prepare_data_for_upload.py --sft_dataset ../sft_dataset.jsonl --output vast_training_package.zip

After creating the zip:
1. Upload to cloud storage (GCS, S3, etc.) or use Vast.ai's file transfer
2. On Vast.ai instance: wget <url> && unzip vast_training_package.zip
"""

import os
import sys
import json
import zipfile
import argparse
import shutil
from pathlib import Path
from datetime import datetime


def validate_dataset(dataset_path: str) -> dict:
    """Validate the SFT dataset and return statistics."""
    print(f"Validating dataset: {dataset_path}")
    
    stats = {
        "total_samples": 0,
        "valid_samples": 0,
        "invalid_samples": 0,
        "avg_prompt_length": 0,
        "avg_response_length": 0,
        "errors": []
    }
    
    prompt_lengths = []
    response_lengths = []
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            stats["total_samples"] += 1
            
            try:
                data = json.loads(line)
                
                # Check required fields
                if "prompt" not in data:
                    stats["errors"].append(f"Line {line_num}: Missing 'prompt' field")
                    stats["invalid_samples"] += 1
                    continue
                    
                if "response" not in data:
                    stats["errors"].append(f"Line {line_num}: Missing 'response' field")
                    stats["invalid_samples"] += 1
                    continue
                
                prompt_lengths.append(len(data["prompt"]))
                response_lengths.append(len(data["response"]))
                stats["valid_samples"] += 1
                
            except json.JSONDecodeError as e:
                stats["errors"].append(f"Line {line_num}: Invalid JSON - {e}")
                stats["invalid_samples"] += 1
    
    if prompt_lengths:
        stats["avg_prompt_length"] = sum(prompt_lengths) / len(prompt_lengths)
        stats["avg_response_length"] = sum(response_lengths) / len(response_lengths)
        stats["min_prompt_length"] = min(prompt_lengths)
        stats["max_prompt_length"] = max(prompt_lengths)
        stats["min_response_length"] = min(response_lengths)
        stats["max_response_length"] = max(response_lengths)
    
    return stats


def create_training_package(
    sft_dataset: str,
    output_path: str,
    include_chat_format: bool = True
):
    """Create a zip package for Vast.ai upload."""
    
    script_dir = Path(__file__).parent
    
    print("=" * 60)
    print("Creating Vast.ai Training Package")
    print("=" * 60)
    
    # Validate dataset
    stats = validate_dataset(sft_dataset)
    print(f"\nDataset Statistics:")
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Valid samples: {stats['valid_samples']}")
    print(f"  Invalid samples: {stats['invalid_samples']}")
    if stats['valid_samples'] > 0:
        print(f"  Avg prompt length: {stats['avg_prompt_length']:.0f} chars")
        print(f"  Avg response length: {stats['avg_response_length']:.0f} chars")
    
    if stats['invalid_samples'] > 0:
        print(f"\nWarnings ({len(stats['errors'])} issues):")
        for error in stats['errors'][:5]:
            print(f"  - {error}")
        if len(stats['errors']) > 5:
            print(f"  ... and {len(stats['errors']) - 5} more")
    
    if stats['valid_samples'] == 0:
        print("\nERROR: No valid samples in dataset!")
        sys.exit(1)
    
    # Create zip file
    print(f"\nCreating package: {output_path}")
    
    with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        # Add training script
        zf.write(script_dir / "train_sft.py", "train_sft.py")
        print("  Added: train_sft.py")
        
        # Add requirements
        zf.write(script_dir / "requirements_vast.txt", "requirements_vast.txt")
        print("  Added: requirements_vast.txt")
        
        # Add setup script
        zf.write(script_dir / "setup_vastai.sh", "setup_vastai.sh")
        print("  Added: setup_vastai.sh")
        
        # Add dataset
        zf.write(sft_dataset, "sft_dataset.jsonl")
        print("  Added: sft_dataset.jsonl")
        
        # Add chat format if exists and requested
        if include_chat_format:
            chat_dataset = Path(sft_dataset).with_suffix(".chat.jsonl")
            if chat_dataset.exists():
                zf.write(chat_dataset, "sft_dataset.chat.jsonl")
                print("  Added: sft_dataset.chat.jsonl")
        
        # Add README
        readme_content = f"""# MedGemma SFT Training Package

Created: {datetime.now().isoformat()}
Dataset samples: {stats['valid_samples']}

## Quick Start

1. Upload this package to your Vast.ai instance
2. Extract: `unzip vast_training_package.zip`
3. Set HuggingFace token: `export HF_TOKEN=your_token`
4. Run setup: `chmod +x setup_vastai.sh && ./setup_vastai.sh`
5. Start training: `python train_sft.py --dataset sft_dataset.jsonl`

## Files

- train_sft.py: Main training script
- requirements_vast.txt: Python dependencies
- setup_vastai.sh: Environment setup script
- sft_dataset.jsonl: Training data

## Training Options

```bash
python train_sft.py \\
    --dataset sft_dataset.jsonl \\
    --output_dir ./outputs \\
    --epochs 3 \\
    --batch_size 1 \\
    --gradient_accumulation 8 \\
    --learning_rate 2e-4 \\
    --lora_r 32 \\
    --lora_alpha 64
```

For all options: `python train_sft.py --help`

## GPU Requirements

- Minimum: 24GB VRAM (RTX 4090, A6000)
- Recommended: 48GB+ VRAM (A100, H100)

With 4-bit quantization (default), MedGemma-27B fits in ~24GB VRAM.
"""
        zf.writestr("README.md", readme_content)
        print("  Added: README.md")
    
    # Print package info
    package_size = os.path.getsize(output_path) / 1024 / 1024
    print(f"\nPackage created successfully!")
    print(f"  Path: {output_path}")
    print(f"  Size: {package_size:.1f} MB")
    print()
    print("Next steps:")
    print("  1. Upload to cloud storage or Vast.ai instance")
    print("  2. On Vast.ai: unzip and run setup_vastai.sh")
    print("  3. Start training with: python train_sft.py --dataset sft_dataset.jsonl")


def main():
    parser = argparse.ArgumentParser(description="Prepare training package for Vast.ai")
    parser.add_argument("--sft_dataset", type=str, required=True,
                        help="Path to SFT dataset (JSONL)")
    parser.add_argument("--output", type=str, default="vast_training_package.zip",
                        help="Output zip file path")
    parser.add_argument("--no_chat", action="store_true",
                        help="Don't include chat format dataset")
    args = parser.parse_args()
    
    if not os.path.exists(args.sft_dataset):
        print(f"ERROR: Dataset not found: {args.sft_dataset}")
        sys.exit(1)
    
    create_training_package(
        sft_dataset=args.sft_dataset,
        output_path=args.output,
        include_chat_format=not args.no_chat
    )


if __name__ == "__main__":
    main()
