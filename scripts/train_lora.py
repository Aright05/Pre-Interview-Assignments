"""Stage A LoRA Fine-Tuning Pipeline for Agriculture Small Language Model (SLM).

Target Model: Qwen/Qwen2.5-0.5B-Instruct
Target Task: Stage A (Task 1: Query Understanding & Agricultural Entity Extraction)
Target Hardware: NVIDIA RTX 3050 Laptop GPU (6 GB VRAM) on Windows

Modes:
- Default: Dry-Run Mode (validates dataset, loads model/tokenizer, checks PEFT parameters,
           measures VRAM, verifies training config without starting optimizer steps or altering weights).
- Smoke Test: '--smoke-test' (limits to 20 optimizer steps, saves to models/adapters/qwen2.5-0.5b-smoke-test/,
              records peak VRAM, loss, and handles CUDA OOM gracefully).
- Full Training: Explicitly requires '--train' flag (trains for full configured epochs to models/adapters/qwen2.5-0.5b-stage-a/).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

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


class Task1SFTDataset:
    """PyTorch Dataset wrapper for Task 1 records with prompt-loss masking."""

    def __init__(self, records: List[Dict[str, Any]], tokenizer: Any, max_seq_length: int = 256) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        
        # 1. Prompt messages (system + user)
        prompt_messages = [
            {"role": "system", "content": rec["instruction"]},
            {"role": "user", "content": rec["input"]},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

        # 2. Assistant response messages
        full_messages = [
            {"role": "system", "content": rec["instruction"]},
            {"role": "user", "content": rec["input"]},
            {"role": "assistant", "content": rec["output"]},
        ]
        full_text = self.tokenizer.apply_chat_template(
            full_messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        full_enc = self.tokenizer(
            full_text,
            max_length=self.max_seq_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        input_ids = full_enc["input_ids"]

        # 3. Label construction with prompt masking (-100)
        labels = input_ids.copy()
        prompt_len = min(len(prompt_ids), len(labels))
        for i in range(prompt_len):
            labels[i] = -100

        full_enc["labels"] = labels
        return full_enc


def run_dry_run_validation(config_path: str = "configs/lora_config.yaml") -> Dict[str, Any]:
    """Executes a non-destructive dry-run validation of the training pipeline."""
    print("=" * 68)
    print(" Agriculture SLM: Stage A LoRA Training Setup (Dry-Run Mode)")
    print(" Target: Qwen/Qwen2.5-0.5B-Instruct | Task 1 JSON Extraction")
    print("=" * 68)

    cfg_file = Path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file missing: {cfg_file}")
    with cfg_file.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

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

    # Validate Task 1 Datasets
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

    # Load Tokenizer (Cached locally, zero download)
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

    # Load Base Model in configured precision on GPU and attach PEFT LoRA Config
    print(f"\n[4/6] Initializing Model & LoRA Adapter Configuration:")
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, TaskType

    use_bf16 = cfg.get("training", {}).get("bf16", False)
    use_fp16 = cfg.get("training", {}).get("fp16", False)
    if use_bf16 and cuda_available:
        torch_dtype = torch.bfloat16
    elif use_fp16 and cuda_available:
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    if cuda_available:
        torch.cuda.empty_cache()
        mem_before = format_mb(torch.cuda.memory_allocated(0))

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch_dtype,
        device_map="auto" if cuda_available else None,
        local_files_only=True,
        trust_remote_code=cfg["model"]["trust_remote_code"],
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

    train_cfg = cfg["training"]
    total_records = val_report["train"]["total_task1_loaded"]
    effective_batch_size = train_cfg["per_device_train_batch_size"] * train_cfg["gradient_accumulation_steps"]
    total_train_steps = math.ceil(total_records / effective_batch_size) * train_cfg["num_train_epochs"]
    warmup_steps = train_cfg.get("warmup_steps", 50)
    eval_steps = train_cfg.get("eval_steps", 250)
    save_steps = train_cfg.get("save_steps", 500)
    save_total_limit = train_cfg.get("save_total_limit", 2)
    output_dir = train_cfg["output_dir"]

    # Verify output directory separation from smoke tests
    protected_smoke_dirs = [
        "models/adapters/qwen2.5-0.5b-smoke-test",
        "models/adapters/qwen2.5-0.5b-bf16-smoke-test",
    ]
    is_separate_output = Path(output_dir).resolve() not in [Path(p).resolve() for p in protected_smoke_dirs]

    print(f"\n[5/6] Planned Training Execution Parameters:")
    print(f"  - Precision Mode:             {'bfloat16 (native)' if use_bf16 else ('float16' if use_fp16 else 'float32')}")
    print(f"  - Batch Size per Device:      {train_cfg['per_device_train_batch_size']}")
    print(f"  - Gradient Accumulation:      {train_cfg['gradient_accumulation_steps']}")
    print(f"  - Effective Batch Size:       {effective_batch_size}")
    print(f"  - Learning Rate:              {train_cfg['learning_rate']}")
    print(f"  - Warmup Steps:               {warmup_steps} (linear schedule)")
    print(f"  - Total Epochs:               {train_cfg['num_train_epochs']}")
    print(f"  - Total Optimization Steps:   {total_train_steps:,} (ceil({total_records} / {effective_batch_size}))")
    print(f"  - Evaluation Frequency:       Every {eval_steps} steps")
    print(f"  - Checkpoint Save Frequency:  Every {save_steps} steps (Keep max {save_total_limit})")
    print(f"  - Checkpoint Save Path:       {output_dir}")
    print(f"  - Output Dir Separation:      {'CONFIRMED (Isolated from smoke tests)' if is_separate_output else 'COLLISION DETECTED'}")

    print(f"\n[6/6] Dry-Run Safety Check:")
    print("  [SUCCESS] Dry-run completed with zero optimizer steps and zero weight modifications.")
    print("  [NOTICE] Actual training was NOT started.")
    print("  To execute a 20-step smoke test, run: python scripts/train_lora.py --smoke-test")
    print("  To execute full training, run:        python scripts/train_lora.py --train")
    print("=" * 68)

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
        "effective_batch_size": effective_batch_size,
        "max_seq_length": cfg["data"]["max_seq_length"],
    }


def execute_training(
    config_path: str = "configs/lora_bf16_config.yaml",
    is_smoke_test: bool = False,
    is_bf16_smoke_test: bool = False,
    resume_from_checkpoint: bool = False,
) -> None:
    """Executes LoRA training: FP16 smoke test, BF16 smoke test, OR full training."""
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

    is_smoke = is_smoke_test or is_bf16_smoke_test

    if is_bf16_smoke_test:
        output_dir = "models/adapters/qwen2.5-0.5b-bf16-smoke-test"
        max_steps = 20
        eval_steps = 10
        save_steps = 20
        warmup_steps = 0
        num_train_epochs = 1
        use_bf16 = True
        use_fp16 = False
        mode_label = "20-Step BF16 Smoke Test"
    elif is_smoke_test:
        output_dir = "models/adapters/qwen2.5-0.5b-smoke-test"
        max_steps = 20
        eval_steps = 10
        save_steps = 20
        warmup_steps = 0
        num_train_epochs = 1
        use_bf16 = False
        use_fp16 = True
        mode_label = "20-Step FP16 Smoke Test"
    else:
        output_dir = cfg["training"]["output_dir"]
        max_steps = -1
        eval_steps = cfg["training"]["eval_steps"]
        save_steps = cfg["training"]["save_steps"]
        warmup_steps = cfg["training"].get("warmup_steps", 50)
        num_train_epochs = cfg["training"]["num_train_epochs"]
        use_bf16 = cfg["training"].get("bf16", False)
        use_fp16 = cfg["training"].get("fp16", True)
        mode_label = "Full Stage A Training"

        # Safety Guard 1: Prevent overwriting smoke-test adapter directories
        protected_smoke_dirs = [
            "models/adapters/qwen2.5-0.5b-smoke-test",
            "models/adapters/qwen2.5-0.5b-bf16-smoke-test",
        ]
        norm_output_dir = Path(output_dir).resolve()
        for p in protected_smoke_dirs:
            if norm_output_dir == Path(p).resolve():
                raise ValueError(
                    f"Full training output_dir '{output_dir}' cannot overwrite smoke-test adapter directory '{p}'! "
                    f"Please configure a distinct directory (e.g. models/adapters/qwen2.5-0.5b-stage-a)."
                )

        # Safety Guard 2: Prevent accidental unverified FP16 execution
        if use_fp16 and not use_bf16:
            logger.warning(
                "NOTICE: Full training invoked with FP16 configuration. "
                "BF16 has been validated as the stable standard for RTX 3050 (sm_86). "
                "To ensure 100% gradient stability, use configs/lora_bf16_config.yaml."
            )

    print("=" * 68)
    print(f" Agriculture SLM: Commencing {mode_label}")
    print(f" Output Directory: {output_dir}")
    print(f" Precision Mode:   {'bfloat16' if use_bf16 else ('float16' if use_fp16 else 'float32')}")
    print("=" * 68)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 2. Load validated data
    train_recs, train_rep = load_task1_dataset(cfg["data"]["train_file"])
    val_recs, val_rep = load_task1_dataset(cfg["data"]["validation_file"])
    print(f"Loaded Task 1 records: {len(train_recs)} train | {len(val_recs)} val")

    # 3. Tokenizer
    model_id = cfg["model"]["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_len = cfg["data"]["max_seq_length"]
    train_dataset = Task1SFTDataset(train_recs, tokenizer, max_seq_length=max_len)
    val_dataset = Task1SFTDataset(val_recs, tokenizer, max_seq_length=max_len)

    # 4. Explicit CUDA initialization and memory monitoring setup
    torch.cuda.init()
    active_device = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(active_device)
    print(f"Active CUDA device: [{active_device}] {device_name}")

    # Reset peak memory stats safely using active device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(active_device)

    try:
        model_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=model_dtype,
            device_map="auto",
            local_files_only=True,
        )
        actual_model_dtype = next(base_model.parameters()).dtype
        print(f"Base model loaded. Verified parameter dtype: {actual_model_dtype}")
        if actual_model_dtype != model_dtype:
            raise RuntimeError(f"Precision mismatch: expected {model_dtype}, got {actual_model_dtype}")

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
        is_smoke = is_smoke_test or is_bf16_smoke_test
        training_args = TrainingArguments(
            output_dir=output_dir,
            learning_rate=train_cfg["learning_rate"],
            per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
            per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
            gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
            num_train_epochs=num_train_epochs,
            max_steps=max_steps,
            warmup_steps=warmup_steps,
            weight_decay=train_cfg["weight_decay"],
            logging_steps=1 if is_smoke else train_cfg["logging_steps"],
            eval_strategy="steps",
            eval_steps=eval_steps,
            save_strategy="steps",
            save_steps=save_steps,
            save_total_limit=1 if is_smoke else train_cfg["save_total_limit"],
            bf16=use_bf16,
            fp16=use_fp16,
            seed=train_cfg["seed"],
            dataloader_pin_memory=train_cfg["dataloader_pin_memory"],
            report_to="none",
        )

        data_collator = DataCollatorForSeq2Seq(
            tokenizer,
            pad_to_multiple_of=8,
            return_tensors="pt",
            padding=True,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
        )

        print(f"Trainer initialized: bf16={training_args.bf16}, fp16={training_args.fp16}")
        scaler_active = trainer.accelerator.scaler is not None
        print(f"Accelerate GradScaler active: {scaler_active}")

        # Check for checkpoint resume
        latest_checkpoint = None
        if resume_from_checkpoint:
            checkpoints = list(Path(output_dir).glob("checkpoint-*"))
            if checkpoints:
                checkpoints.sort(key=lambda p: int(p.name.split("-")[1]))
                latest_checkpoint = str(checkpoints[-1])
                print(f"Resuming training from checkpoint: {latest_checkpoint}")
            else:
                print("No existing checkpoints found. Starting training from step 0.")

        print("\nStarting execution loop...")
        train_result = trainer.train(resume_from_checkpoint=latest_checkpoint)

        # Measure peak memory on active device
        peak_vram_mb = format_mb(torch.cuda.max_memory_allocated(active_device))
        reserved_vram_mb = format_mb(torch.cuda.max_memory_reserved(active_device))
        print(f"\nExecution finished successfully!")
        print(f"  - Peak Allocated VRAM: {peak_vram_mb} MB")
        print(f"  - Peak Reserved VRAM:  {reserved_vram_mb} MB")

        # Save adapter
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(f"  - Adapter successfully saved to: {output_dir}")

        # Post-training weight audit
        adapter_weights_file = Path(output_dir) / "adapter_model.safetensors"
        weights_finite = True
        total_tensors = 0
        total_elements = 0
        nan_elements = 0
        inf_elements = 0
        if adapter_weights_file.exists():
            from safetensors.torch import load_file
            loaded_tensors = load_file(str(adapter_weights_file))
            for t_name, t_val in loaded_tensors.items():
                total_tensors += 1
                total_elements += t_val.numel()
                n_nan = torch.isnan(t_val).sum().item()
                n_inf = torch.isinf(t_val).sum().item()
                if n_nan > 0 or n_inf > 0:
                    weights_finite = False
                    nan_elements += n_nan
                    inf_elements += n_inf
            print(f"\n[Saved Adapter Weight Audit]")
            print(f"  - Adapter file:      {adapter_weights_file}")
            print(f"  - Total Tensors:     {total_tensors}")
            print(f"  - Total Elements:    {total_elements:,}")
            print(f"  - All Finite:        {weights_finite}")
            print(f"  - NaN Elements:      {nan_elements}")
            print(f"  - Inf Elements:      {inf_elements}")

        # Extract gradient norm logs
        grad_norms = []
        nan_grad_norms = 0
        for log in trainer.state.log_history:
            if "grad_norm" in log:
                gn = log["grad_norm"]
                grad_norms.append(gn)
                if gn is None or math.isnan(gn) or math.isinf(gn):
                    nan_grad_norms += 1
        print(f"\n[Gradient Norm Analysis]")
        print(f"  - Total grad_norm steps: {len(grad_norms)}")
        print(f"  - NaN/Inf grad_norms:    {nan_grad_norms}")

        # Save metrics log
        metrics_file = Path(output_dir) / "training_metrics.json"
        mode_name = "bf16_smoke_test" if is_bf16_smoke_test else ("smoke_test" if is_smoke_test else "full_training")
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump({
                "mode": mode_name,
                "precision": "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32"),
                "max_steps": max_steps,
                "global_step": trainer.state.global_step,
                "final_train_loss": train_result.training_loss,
                "train_runtime_seconds": round(train_result.metrics.get("train_runtime", 0.0), 2),
                "train_samples_per_second": round(train_result.metrics.get("train_samples_per_second", 0.0), 2),
                "peak_allocated_vram_mb": peak_vram_mb,
                "peak_reserved_vram_mb": reserved_vram_mb,
                "grad_norms": [float(g) if isinstance(g, (int, float)) and not (math.isnan(g) or math.isinf(g)) else "NaN" for g in grad_norms],
                "nan_grad_norm_count": nan_grad_norms,
                "adapter_weights_finite": weights_finite,
                "total_adapter_parameters": total_elements,
                "log_history": trainer.state.log_history,
            }, f, indent=2)
        print(f"  - Metrics log saved to: {metrics_file}")
        print("=" * 68)

    except torch.cuda.OutOfMemoryError as oom:
        print(f"\n[FATAL ERROR] CUDA Out of Memory (OOM) encountered during {mode_label}.")
        print("Peak memory before failure:")
        print(f"  - Allocated: {format_mb(torch.cuda.memory_allocated(active_device))} MB")
        print(f"  - Reserved:  {format_mb(torch.cuda.memory_reserved(active_device))} MB")
        print("Try reducing sequence length or disabling gradient accumulation caching.")
        torch.cuda.empty_cache()
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Stage A LoRA Training Setup and Runner")
    parser.add_argument("--config", default="configs/lora_bf16_config.yaml", help="Path to config YAML (default: configs/lora_bf16_config.yaml)")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Execute a 20-step FP16 smoke test, saving to models/adapters/qwen2.5-0.5b-smoke-test/.",
    )
    parser.add_argument(
        "--bf16-smoke-test",
        action="store_true",
        help="Execute a 20-step BF16 smoke test, saving to models/adapters/qwen2.5-0.5b-bf16-smoke-test/.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Execute full training to models/adapters/qwen2.5-0.5b-stage-a/.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint in output_dir if available.",
    )
    args = parser.parse_args()

    modes_selected = sum([bool(args.smoke_test), bool(args.bf16_smoke_test), bool(args.train)])
    if modes_selected > 1:
        raise ValueError("Cannot specify multiple execution modes simultaneously.")

    if args.bf16_smoke_test:
        execute_training(config_path=args.config, is_bf16_smoke_test=True, resume_from_checkpoint=args.resume)
    elif args.smoke_test:
        execute_training(config_path=args.config, is_smoke_test=True, resume_from_checkpoint=args.resume)
    elif args.train:
        execute_training(config_path=args.config, is_smoke_test=False, resume_from_checkpoint=args.resume)
    else:
        run_dry_run_validation(config_path=args.config)


if __name__ == "__main__":
    main()
