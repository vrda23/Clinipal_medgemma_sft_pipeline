"""
SFT Training Script for MedGemma-27B — Clinical Error Detection

Fine-tunes MedGemma-27B-IT using QLoRA (4-bit quantization + LoRA) for
clinical error detection in emergency department documentation.

Part of the Clinipal project:
    https://github.com/IvanLuksic/medgemma-next

Training dataset:
    https://huggingface.co/datasets/Vrda/synthetic-medical-mistakes-dataset

Trained adapter:
    https://huggingface.co/Vrda/medgemma-27b-clinical-error-sft

Usage:
    python train_sft.py --dataset sft_dataset.jsonl --output_dir ./outputs

    # Full configuration (matches our published adapter):
    python train_sft.py \\
        --dataset sft_dataset.jsonl \\
        --output_dir ./outputs \\
        --epochs 3 \\
        --batch_size 1 \\
        --gradient_accumulation 8 \\
        --learning_rate 2e-4 \\
        --lora_r 32 \\
        --lora_alpha 64 \\
        --max_seq_length 2048

Requirements:
    - GPU with at least 24GB VRAM (RTX 4090, A6000, A100, H100, etc.)
    - CUDA 12.1+
    - See requirements.txt for Python dependencies

Authors: J. Vrdoljak, I. Luksic, D. Baric
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional

import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from trl import SFTTrainer, SFTConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('training.log')
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

class TrainingConfig:
    """Configuration for SFT training."""
    
    def __init__(self, args):
        # Model configuration
        self.model_name = args.model_name
        self.use_4bit = args.use_4bit
        self.use_8bit = args.use_8bit
        self.use_flash_attention = args.flash_attention
        
        # LoRA configuration
        self.lora_r = args.lora_r
        self.lora_alpha = args.lora_alpha
        self.lora_dropout = args.lora_dropout
        self.lora_target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]
        
        # Training configuration
        self.num_epochs = args.epochs
        self.batch_size = args.batch_size
        self.gradient_accumulation_steps = args.gradient_accumulation
        self.learning_rate = args.learning_rate
        self.warmup_ratio = args.warmup_ratio
        self.max_seq_length = args.max_seq_length
        self.weight_decay = args.weight_decay
        
        # Output configuration
        self.output_dir = args.output_dir
        self.save_steps = args.save_steps
        self.eval_steps = args.eval_steps
        self.logging_steps = args.logging_steps
        
        # Dataset configuration
        self.dataset_path = args.dataset
        self.val_split = args.val_split
        
        # Misc
        self.seed = args.seed
        self.bf16 = torch.cuda.is_bf16_supported()
        self.gradient_checkpointing = args.gradient_checkpointing
        
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps
    
    def print_config(self):
        logger.info("=" * 60)
        logger.info("TRAINING CONFIGURATION")
        logger.info("=" * 60)
        logger.info(f"Model: {self.model_name}")
        logger.info(f"Quantization: {'4-bit' if self.use_4bit else '8-bit' if self.use_8bit else 'None'}")
        logger.info(f"LoRA r={self.lora_r}, alpha={self.lora_alpha}")
        logger.info(f"Epochs: {self.num_epochs}")
        logger.info(f"Batch size: {self.batch_size} (effective: {self.effective_batch_size()})")
        logger.info(f"Learning rate: {self.learning_rate}")
        logger.info(f"Max sequence length: {self.max_seq_length}")
        logger.info(f"BF16: {self.bf16}")
        logger.info(f"Gradient checkpointing: {self.gradient_checkpointing}")
        logger.info("=" * 60)


# =============================================================================
# DATA LOADING
# =============================================================================

def load_sft_dataset(dataset_path: str, val_split: float = 0.1) -> tuple:
    """
    Load SFT dataset from JSONL file.
    
    Expected format (per line):
    {
        "id": "...",
        "prompt": "...",
        "response": "...",
        "metadata": {...}
    }
    
    Returns:
        tuple: (train_dataset, val_dataset)
    """
    logger.info(f"Loading dataset from {dataset_path}...")
    
    # Load JSONL file
    data = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    logger.info(f"Loaded {len(data)} samples")
    
    # Convert to format expected by SFTTrainer
    # SFTTrainer expects a 'text' field or 'messages' field
    formatted_data = []
    for item in data:
        # Create full text: prompt + response
        full_text = item['prompt'] + item['response']
        
        formatted_data.append({
            'id': item.get('id', ''),
            'text': full_text,
            'prompt': item['prompt'],
            'response': item['response'],
            'completion': item['response'],  # TRL expects 'completion' field
        })
    
    # Create dataset
    dataset = Dataset.from_list(formatted_data)
    
    # Split into train/val
    if val_split > 0:
        split = dataset.train_test_split(test_size=val_split, seed=42)
        train_dataset = split['train']
        val_dataset = split['test']
        logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    else:
        train_dataset = dataset
        val_dataset = None
        logger.info(f"Train: {len(train_dataset)}, Val: None")
    
    return train_dataset, val_dataset


def load_chat_sft_dataset(dataset_path: str, val_split: float = 0.1) -> tuple:
    """
    Load chat-format SFT dataset.
    
    Expected format (per line):
    {
        "id": "...",
        "messages": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."}
        ]
    }
    """
    logger.info(f"Loading chat dataset from {dataset_path}...")
    
    data = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    logger.info(f"Loaded {len(data)} chat samples")
    
    dataset = Dataset.from_list(data)
    
    if val_split > 0:
        split = dataset.train_test_split(test_size=val_split, seed=42)
        return split['train'], split['test']
    
    return dataset, None


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model_and_tokenizer(config: TrainingConfig):
    """
    Load MedGemma model with QLoRA configuration.
    
    Returns:
        tuple: (model, tokenizer)
    """
    logger.info(f"Loading model: {config.model_name}")
    
    # Quantization config
    if config.use_4bit:
        logger.info("Using 4-bit quantization (QLoRA)")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if config.bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    elif config.use_8bit:
        logger.info("Using 8-bit quantization")
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )
    else:
        bnb_config = None
        logger.info("No quantization - using full precision")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=True,
        padding_side="right",
    )
    
    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Load model
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if config.bf16 else torch.float16,
        "device_map": "auto",
    }
    
    if bnb_config:
        model_kwargs["quantization_config"] = bnb_config
    
    if config.use_flash_attention:
        model_kwargs["attn_implementation"] = "flash_attention_2"
        logger.info("Using Flash Attention 2")
    
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        **model_kwargs
    )
    
    # Prepare for k-bit training
    if config.use_4bit or config.use_8bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.gradient_checkpointing
        )
    
    # Apply LoRA
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")
    
    return model, tokenizer


# =============================================================================
# TRAINING
# =============================================================================

def train(
    model,
    tokenizer,
    train_dataset,
    val_dataset,
    config: TrainingConfig
):
    """
    Run SFT training.
    """
    logger.info("Starting SFT training...")
    
    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Training arguments
    training_args = SFTConfig(
        output_dir=config.output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps if val_dataset else None,
        eval_strategy="steps" if val_dataset else "no",
        save_strategy="steps",
        bf16=config.bf16,
        fp16=not config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if config.gradient_checkpointing else None,
        optim="paged_adamw_8bit" if config.use_4bit else "adamw_torch",
        packing=False,  # Don't pack multiple examples (our examples are long)
        dataset_text_field="text",
        max_length=config.max_seq_length,  # Use max_length instead of max_seq_length for newer TRL
        load_best_model_at_end=True if val_dataset else False,
        save_total_limit=3,
        report_to="none",
        seed=config.seed,
    )
    
    # Create trainer (use processing_class for newer TRL versions)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    
    # Train
    logger.info("=" * 60)
    logger.info("TRAINING STARTED")
    logger.info(f"Total samples: {len(train_dataset)}")
    logger.info(f"Epochs: {config.num_epochs}")
    logger.info(f"Effective batch size: {config.effective_batch_size()}")
    logger.info(f"Total steps: ~{len(train_dataset) // config.effective_batch_size() * config.num_epochs}")
    logger.info("=" * 60)
    
    start_time = datetime.now()
    trainer.train()
    end_time = datetime.now()
    
    logger.info(f"Training completed in {end_time - start_time}")
    
    # Save final model
    final_dir = os.path.join(config.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    
    logger.info(f"Model saved to {final_dir}")
    
    # Save training config
    config_path = os.path.join(config.output_dir, "training_config.json")
    with open(config_path, 'w') as f:
        json.dump({
            "model_name": config.model_name,
            "lora_r": config.lora_r,
            "lora_alpha": config.lora_alpha,
            "num_epochs": config.num_epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "max_seq_length": config.max_seq_length,
            "training_time": str(end_time - start_time),
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset) if val_dataset else 0,
        }, f, indent=2)
    
    return trainer


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="SFT Training for MedGemma on Vast.ai")
    
    # Model
    parser.add_argument("--model_name", type=str, default="google/medgemma-27b-it",
                        help="HuggingFace model name or path")
    parser.add_argument("--use_4bit", action="store_true", default=True,
                        help="Use 4-bit quantization (QLoRA)")
    parser.add_argument("--use_8bit", action="store_true", default=False,
                        help="Use 8-bit quantization")
    parser.add_argument("--flash_attention", action="store_true", default=False,
                        help="Use Flash Attention 2")
    
    # LoRA
    parser.add_argument("--lora_r", type=int, default=32,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=64,
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05,
                        help="LoRA dropout")
    
    # Training
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Per-device batch size")
    parser.add_argument("--gradient_accumulation", type=int, default=8,
                        help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="Warmup ratio")
    parser.add_argument("--max_seq_length", type=int, default=2048,
                        help="Maximum sequence length")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True,
                        help="Use gradient checkpointing to save memory")
    
    # Data
    parser.add_argument("--dataset", type=str, required=True,
                        help="Path to SFT dataset (JSONL)")
    parser.add_argument("--chat_format", action="store_true", default=False,
                        help="Use chat format dataset")
    parser.add_argument("--val_split", type=float, default=0.1,
                        help="Validation split ratio")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="./outputs",
                        help="Output directory for checkpoints and model")
    parser.add_argument("--save_steps", type=int, default=50,
                        help="Save checkpoint every N steps")
    parser.add_argument("--eval_steps", type=int, default=50,
                        help="Evaluate every N steps")
    parser.add_argument("--logging_steps", type=int, default=10,
                        help="Log every N steps")
    
    # Misc
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    return parser.parse_args()


def main():
    args = parse_args()
    config = TrainingConfig(args)
    
    # Print configuration
    config.print_config()
    
    # Check GPU
    if not torch.cuda.is_available():
        logger.error("CUDA is not available! This script requires a GPU.")
        sys.exit(1)
    
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Load dataset
    if args.chat_format:
        train_dataset, val_dataset = load_chat_sft_dataset(config.dataset_path, config.val_split)
    else:
        train_dataset, val_dataset = load_sft_dataset(config.dataset_path, config.val_split)
    
    # Load model
    model, tokenizer = load_model_and_tokenizer(config)
    
    # Train
    trainer = train(model, tokenizer, train_dataset, val_dataset, config)
    
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE!")
    logger.info(f"Model saved to: {config.output_dir}/final")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
