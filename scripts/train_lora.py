"""Stage A LoRA Fine-Tuning Pipeline for Agriculture Small Language Model (SLM).

Target Model: Qwen/Qwen2.5-0.5B-Instruct
Target Task: Stage A (Task 1: Query Understanding & Agricultural Entity Extraction)
Target Hardware: NVIDIA RTX 3050 Laptop GPU (6 GB VRAM) on Windows

Modes:
- Default: Dry-Run Mode (validates dataset, loads model/tokenizer, checks PEFT parameters,
           measures VRAM, verifies training config without starting optimizer steps or altering weights).
- Actual Training: Explicitly requires '--train' flag.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

# Ensure project root is on sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import yaml
from scripts.validate_training_setup import load_task1_dataset, validate_training_datasets

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def format_mb(bytes_val: int) -> float:
    """Helper to convert bytes into MB."""
    return round(bytes_val / (1024 * 1024), 2)


def format_example_for_chat(
    tokenizer: Any,
    example: Dict[str, Any],
    max_length: int = 256,
) -> Dict[str, Any]:
    """Formats an SFT example into tokenized prompt + target using Qwen chat template."""
    messages = [
        {"role": "system", "content": example["instruction"]},
        {"role": "user", "content": example["input"]},
        {"role": "assistant", "content": example["output"]},
    ]
    # Format with chat template
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    encoded = tokenizer(
        full_text,
        max_length=max_length,
        truncation=True,
        padding=False,
        return_tensors=None,
    )
    return encoded


class Task1SFTDataset:
    """PyTorch Dataset wrapper for Task 1 records."""

    def __init__(self, records: List[Dict[str, Any]], tokenizer: Any, max_seq_length: int = 256) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        messages = [
            {"role": "system", "content": rec["instruction"]},
            {"role": "user", "content": rec["input"]},
            {"role": "assistant", "content": rec["output"]},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        enc = self.tokenizer(
            text,
            max_length=self.max_seq_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        enc["labels"] = enc["input_ids"].copy()
        return enc


def run_dry_run_validation(config_path: str = "configs/lora_config.yaml") -> Dict[str, Any]:
    """Executes a non-destructive dry-run validation of the training pipeline."""
    print("=" * 68)
    print(" Agriculture SLM: Stage A LoRA Training Setup (Dry-Run Mode)")
    print(" Target: Qwen/Qwen2.5-0.5B-Instruct | Task 1 JSON Extraction")
    print("=" * 68)

    # 1. Load configuration
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file missing: {cfg_file}")
    with cfg_file.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 2. Check PyTorch and CUDA environment
    import torch
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU (No CUDA device)"
    total_vram_mb = format_mb(torch.cuda.get_device_properties(0).total_memory) if cuda_available else 0.0

    print(f"\n[1/6] Hardware Environment:")
    print(f"  - PyTorch version: {torch.__version__}")
    print(f"  - CUDA Available:  {cuda_available}")
    print(f"  - Device:          {device_name}")
    print(f"  - Total VRAM:      {total_vram_mb} MB")

    if not cuda_available:
        logger.warning("CUDA is not available. Training requires a GPU environment.")

    # 3. Validate Task 1 Datasets
    print(f"\n[2/6] Validating Task 1 Datasets:")
    val_report = validate_training_datasets(
        train_file=cfg["data"]["train_file"],
        val_file=cfg["data"]["validation_file"],
        expected_train=15271,
        expected_val=1886,
    )
    print(f"  - Training records loaded:   {val_report['train']['total_task1_loaded']} (Expected: {val_report['expected_train_count']})")
    print(f"  - Validation records loaded: {val_report['validation']['total_task1_loaded']} (Expected: {val_report['expected_val_count']})")
    print(f"  - Task 2 records excluded:   {val_report['train']['excluded_task2_count']} (train) + {val_report['validation']['excluded_task2_count']} (val)")
    print(f"  - Cross-split input leakage: {val_report['cross_split_input_leakage']}")
    print(f"  - Dataset Integrity Status:  {'VALID (100% compliant)' if val_report['overall_valid'] else 'INVALID'}")

    if not val_report["overall_valid"]:
        raise ValueError("Task 1 dataset validation failed. Cannot proceed with setup.")

    # 4. Load Tokenizer (Cached locally, zero download)
    print(f"\n[3/6] Loading Tokenizer:")
    from transformers import AutoTokenizer
    model_id = cfg["model"]["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        local_files_only=True,
        trust_remote_code=cfg["model"]["trust_remote_code"],
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"  - Model ID:       {model_id}")
    print(f"  - Tokenizer Type: {tokenizer.__class__.__name__}")
    print(f"  - Vocab Size:     {len(tokenizer)}")
    print(f"  - Max Seq Length: {cfg['data']['max_seq_length']}")

    # 5. Load Base Model in FP16 on GPU and attach PEFT LoRA Config
    print(f"\n[4/6] Initializing Model & LoRA Adapter Configuration:")
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, TaskType

    torch_dtype = torch.float16 if cfg["training"]["fp16"] and cuda_available else torch.float32

    # Measure memory before model allocation
    if cuda_available:
        torch.cuda.empty_cache()
        mem_before = format_mb(torch.cuda.memory_allocated(0))

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="auto" if cuda_available else None,
        local_files_only=True,
        trust_remote_code=cfg["model"]["trust_remote_code"],
    )

    if cfg["model"]["use_gradient_checkpointing"]:
        base_model.gradient_checkpointing_enable()

    # Configure LoRA
    lora_params = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_params["r"],
        lora_alpha=lora_params["lora_alpha"],
        lora_dropout=lora_params["lora_dropout"],
        bias=lora_params["bias"],
        task_type=TaskType.CAUSAL_LM,
        target_modules=lora_params["target_modules"],
    )

    peft_model = get_peft_model(base_model, peft_config)

    trainable_params, all_params = peft_model.get_nb_trainable_parameters()
    trainable_pct = round(100 * trainable_params / all_params, 4)

    if cuda_available:
        mem_after = format_mb(torch.cuda.memory_allocated(0))
        model_vram_mb = round(mem_after - mem_before, 2)
    else:
        model_vram_mb = 0.0

    print(f"  - Precision:            {torch_dtype}")
    print(f"  - Primary Device:       {peft_model.device}")
    print(f"  - Base Model Params:    {all_params:,}")
    print(f"  - Trainable LoRA Params:{trainable_params:,} ({trainable_pct}%)")
    print(f"  - LoRA Rank (r):        {lora_params['r']}")
    print(f"  - LoRA Alpha:           {lora_params['lora_alpha']}")
    print(f"  - Target Modules:       {lora_params['target_modules']}")
    print(f"  - Model VRAM Allocated: {model_vram_mb} MB")

    # 6. Training Hyperparameters & Output Directory Plan
    train_cfg = cfg["training"]
    total_records = val_report["train"]["total_task1_loaded"]
    effective_batch_size = train_cfg["per_device_train_batch_size"] * train_cfg["gradient_accumulation_steps"]
    total_train_steps = math.ceil(total_records / effective_batch_size) * train_cfg["num_train_epochs"]

    print(f"\n[5/6] Planned Training Execution Parameters:")
    print(f"  - Batch Size per Device:      {train_cfg['per_device_train_batch_size']}")
    print(f"  - Gradient Accumulation:      {train_cfg['gradient_accumulation_steps']}")
    print(f"  - Effective Batch Size:       {train_cfg['per_device_train_batch_size'] * train_cfg['gradient_accumulation_steps']}")
    print(f"  - Learning Rate:              {train_cfg['learning_rate']}")
    print(f"  - Total Epochs:               {train_cfg['num_train_epochs']}")
    print(f"  - Total Optimization Steps:   {total_train_steps:,}")
    print(f"  - Checkpoint Save Path:       {train_cfg['output_dir']}")
    print(f"  - Logging Directory:          {train_cfg['logging_dir']}")

    print(f"\n[6/6] Dry-Run Safety Check:")
    print("  [SUCCESS] Dry-run completed with zero optimizer steps and zero weight modifications.")
    print("  [NOTICE] Actual training was NOT started. To execute training, provide the explicit '--train' argument.")
    print("=" * 68)

    # Clean up GPU memory allocated during dry-run
    del peft_model
    del base_model
    if cuda_available:
        torch.cuda.empty_cache()

    return {
        "status": "dry_run_success",
        "cuda_available": cuda_available,
        "device_name": device_name,
        "total_vram_mb": total_vram_mb,
        "model_vram_mb": model_vram_mb,
        "train_records": val_report["train"]["total_task1_loaded"],
        "val_records": val_report["validation"]["total_task1_loaded"],
        "trainable_params": trainable_params,
        "total_params": all_params,
        "trainable_pct": trainable_pct,
        "effective_batch_size": train_cfg["per_device_train_batch_size"] * train_cfg["gradient_accumulation_steps"],
        "max_seq_length": cfg["data"]["max_seq_length"],
    }


def execute_training(config_path: str = "configs/lora_config.yaml") -> None:
    """Executes actual LoRA training (invoked ONLY with explicit --train flag)."""
    print("\n[WARNING] Executing ACTUAL LoRA Training...")
    cfg_file = Path(config_path)
    with cfg_file.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model, TaskType

    if not torch.cuda.is_available():
        raise RuntimeError("Cannot train without an active CUDA GPU.")

    # Load validated data
    train_recs, _ = load_task1_dataset(cfg["data"]["train_file"])
    val_recs, _ = load_task1_dataset(cfg["data"]["validation_file"])

    model_id = cfg["model"]["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_len = cfg["data"]["max_seq_length"]
    train_dataset = Task1SFTDataset(train_recs, tokenizer, max_seq_length=max_len)
    val_dataset = Task1SFTDataset(val_recs, tokenizer, max_seq_length=max_len)

    # Initialize model
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        local_files_only=True,
    )
    if cfg["model"]["use_gradient_checkpointing"]:
        base_model.gradient_checkpointing_enable()

    lora_params = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_params["r"],
        lora_alpha=lora_params["lora_alpha"],
        lora_dropout=lora_params["lora_dropout"],
        bias=lora_params["bias"],
        task_type=TaskType.CAUSAL_LM,
        target_modules=lora_params["target_modules"],
    )
    model = get_peft_model(base_model, peft_config)

    train_cfg = cfg["training"]
    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        logging_dir=train_cfg["logging_dir"],
        learning_rate=train_cfg["learning_rate"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        num_train_epochs=train_cfg["num_train_epochs"],
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        logging_steps=train_cfg["logging_steps"],
        eval_strategy=train_cfg["eval_strategy"],
        eval_steps=train_cfg["eval_steps"],
        save_strategy=train_cfg["save_strategy"],
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        fp16=train_cfg["fp16"],
        seed=train_cfg["seed"],
        dataloader_pin_memory=train_cfg["dataloader_pin_memory"],
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True),
    )

    trainer.train()

    # Save final adapter weights
    out_dir = Path(train_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"\n[COMPLETED] Adapter saved to: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Stage A LoRA Training Setup and Runner")
    parser.add_argument("--config", default="configs/lora_config.yaml", help="Path to config YAML")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Explicitly execute training. When omitted, runs non-destructive dry-run validation.",
    )
    args = parser.parse_args()

    if args.train:
        execute_training(config_path=args.config)
    else:
        run_dry_run_validation(config_path=args.config)


if __name__ == "__main__":
    main()
