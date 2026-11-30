"""Model Loading and Smoke Test Script for Agriculture Small Language Model (SLM).

Target Model: Qwen/Qwen2.5-0.5B-Instruct
Precision: FP16 (torch.float16)
Device: CUDA GPU (device_map="auto")

This script:
1. Verifies that an NVIDIA GPU with CUDA support is available in PyTorch.
2. Loads the tokenizer and model from Hugging Face Transformers.
3. Reports GPU hardware specifications, device placement, and VRAM memory allocation.
4. Executes a short inference generation test (<= 50 new tokens).
5. Reports output response and post-inference VRAM consumption.
6. Catches CUDA availability issues, network download problems, and memory errors gracefully.
"""

import sys
import traceback


def format_memory_mb(bytes_val: int) -> float:
    """Helper to convert bytes into megabytes (MB)."""
    return round(bytes_val / (1024 * 1024), 2)


def main():
    print("=" * 65)
    print(" Agriculture SLM: Model Loading & Smoke Test")
    print(" Model: Qwen/Qwen2.5-0.5B-Instruct")
    print("=" * 65)

    # 1. Check PyTorch installation and CUDA availability
    try:
        import torch
    except ImportError:
        print("\n[ERROR] PyTorch is not installed in the current environment.")
        print("Please install PyTorch with CUDA support. Example:")
        print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
        sys.exit(1)

    print(f"\n[1/5] Checking PyTorch and CUDA status...")
    print(f"  - PyTorch version: {torch.__version__}")

    if not torch.cuda.is_available():
        print("\n[ERROR] CUDA is not available in the current PyTorch installation.")
        print("Details:")
        print(f"  - torch.cuda.is_available(): False")
        print("Possible causes:")
        print("  1. The installed PyTorch build is CPU-only (e.g. 2.5.1+cpu).")
        print("  2. NVIDIA GPU drivers are missing or not properly initialized.")
        print("\nResolution steps:")
        print("  To enable CUDA, install the CUDA 12.4 compatible PyTorch wheel:")
        print("    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
        sys.exit(1)

    # Gather GPU info
    gpu_count = torch.cuda.device_count()
    current_device = torch.cuda.current_device()
    gpu_name = torch.cuda.get_device_name(current_device)
    vram_total_mb = format_memory_mb(torch.cuda.get_device_properties(current_device).total_memory)

    print(f"  - CUDA Available: True")
    print(f"  - Detected GPU: {gpu_name} (Device ID: {current_device} of {gpu_count})")
    print(f"  - Total GPU VRAM: {vram_total_mb} MB")

    # 2. Check Transformers installation
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("\n[ERROR] The 'transformers' library is not installed.")
        print("Install it using: pip install transformers accelerate")
        sys.exit(1)

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"

    # 3. Load Tokenizer
    print(f"\n[2/5] Loading tokenizer for '{model_id}'...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        print("  - Tokenizer loaded successfully.")
    except Exception as e:
        print(f"\n[ERROR] Failed to download or load tokenizer: {e}")
        print("Please verify your internet connection or Hugging Face access.")
        sys.exit(1)

    # 4. Load Model in FP16 with device_map="auto"
    print(f"\n[3/5] Loading model weights in FP16 (torch.float16)...")
    try:
        # Clear cache before loading
        torch.cuda.empty_cache()
        vram_before = format_memory_mb(torch.cuda.memory_allocated(current_device))

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        vram_after = format_memory_mb(torch.cuda.memory_allocated(current_device))
        print("  - Model weights loaded successfully.")
        print(f"  - Model primary device: {model.device}")
        print(f"  - VRAM allocated by model: {round(vram_after - vram_before, 2)} MB")
        print(f"  - Total VRAM currently allocated: {vram_after} MB")

    except torch.cuda.OutOfMemoryError:
        print("\n[ERROR] CUDA Out of Memory (OOM) encountered during model loading.")
        print("Consider closing background applications that consume VRAM, or use 4-bit/8-bit quantization.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] An error occurred while loading the model: {e}")
        traceback.print_exc()
        sys.exit(1)

    # 5. Run a short inference test
    prompt_text = "What is the importance of soil testing for farmers?"
    print(f"\n[4/5] Running short inference test...")
    print(f"  - Prompt: \"{prompt_text}\"")
    print(f"  - Generation limit: 50 new tokens max")

    try:
        # Format with chat template if supported
        messages = [
            {"role": "system", "content": "You are an expert agricultural advisory assistant."},
            {"role": "user", "content": prompt_text},
        ]
        text_input = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer([text_input], return_tensors="pt").to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False,  # Deterministic greedy decoding for test stability
                temperature=None,
                top_p=None,
            )

        # Slice off input tokens to get only the newly generated response
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0].strip()

        print(f"\n[5/5] Generated Response:")
        print("-" * 65)
        print(response)
        print("-" * 65)

        # 6. Report GPU memory usage after inference
        vram_post_infer = format_memory_mb(torch.cuda.memory_allocated(current_device))
        vram_reserved = format_memory_mb(torch.cuda.memory_reserved(current_device))
        print(f"\nGPU Memory Metrics:")
        print(f"  - Allocated VRAM: {vram_post_infer} MB")
        print(f"  - Reserved VRAM:  {vram_reserved} MB")
        print("=" * 65)
        print(" Smoke test completed successfully!")
        print("=" * 65)

    except torch.cuda.OutOfMemoryError:
        print("\n[ERROR] CUDA Out of Memory (OOM) encountered during text generation.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] An error occurred during inference: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
