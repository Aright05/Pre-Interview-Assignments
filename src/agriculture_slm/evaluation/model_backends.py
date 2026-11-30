"""Unified prediction backend interfaces for three-way Task 1 evaluation:
1. Qwen2.5-0.5B-Instruct Base Model
2. Qwen2.5-0.5B-Instruct + Stage A BF16 LoRA Model
3. Rule-Based Query Parser Baseline
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
import json
import logging
from typing import Any, Dict, List, Optional

from agriculture_slm.evaluation.metrics import (
    normalize_category_prediction,
    normalize_crop_prediction,
    parse_model_prediction,
)
from agriculture_slm.query_parser.rule_based_parser import RuleBasedQueryParser

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_INSTRUCTION = (
    "You are an agricultural query understanding assistant. Analyze the farmer's question "
    "and extract the crop, query_category, and specific_entity in valid JSON format. "
    "Categories must be one of: disease, pest, fertilizer, irrigation, weather, soil, seed, "
    "weed, government_scheme, market_price, general_advisory, or unknown. "
    "If information is missing or uncertain, return null or 'unknown'."
)


@dataclass
class PredictionResult:
    """Standardized prediction output record across all backends."""

    record_id: str
    query_text: str
    backend_name: str
    raw_response: str
    parsed_json: Optional[Dict[str, Any]]
    is_valid_json: bool
    error_reason: Optional[str]
    predicted_crop: Optional[str]
    predicted_category: str
    predicted_entity: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BasePredictionBackend(ABC):
    """Abstract base interface for query understanding prediction backends."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def predict(self, query_text: str, record_id: str) -> PredictionResult:
        """Executes prediction on a single query."""
        raise NotImplementedError

    def predict_batch(self, queries: List[Tuple[str, str]]) -> List[PredictionResult]:
        """Executes predictions over a list of (record_id, query_text) tuples."""
        results: List[PredictionResult] = []
        for rec_id, q_text in queries:
            results.append(self.predict(q_text, rec_id))
        return results

    def unload(self) -> None:
        """Optional hook to release resources (e.g. GPU memory)."""
        pass


class RuleBasedBackend(BasePredictionBackend):
    """Prediction backend wrapping the existing RuleBasedQueryParser baseline."""

    def __init__(self, parser: Optional[RuleBasedQueryParser] = None) -> None:
        super().__init__(name="rule_based_baseline")
        self.parser = parser or RuleBasedQueryParser()

    def predict(self, query_text: str, record_id: str) -> PredictionResult:
        parsed = self.parser.parse(query_text)
        data = {
            "crop": parsed.crop,
            "query_category": parsed.query_category,
            "specific_entity": parsed.specific_entity,
        }
        raw_json = json.dumps(data, ensure_ascii=False)

        pred_crop = normalize_crop_prediction(parsed.crop)
        pred_cat = normalize_category_prediction(parsed.query_category)

        return PredictionResult(
            record_id=record_id,
            query_text=query_text,
            backend_name=self.name,
            raw_response=raw_json,
            parsed_json=data,
            is_valid_json=True,
            error_reason=None,
            predicted_crop=pred_crop,
            predicted_category=pred_cat,
            predicted_entity=parsed.specific_entity,
        )


class HuggingFaceCausalLMBackend(BasePredictionBackend):
    """Inference backend for Hugging Face CausalLM models (Base model or PEFT adapter)."""

    def __init__(
        self,
        name: str,
        base_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_dir: Optional[str] = None,
        device: str = "cuda",
        torch_dtype_str: str = "bfloat16",
        system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
    ) -> None:
        super().__init__(name=name)
        self.base_model_id = base_model_id
        self.adapter_dir = adapter_dir
        self.device = device
        self.torch_dtype_str = torch_dtype_str
        self.system_instruction = system_instruction
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

        self.tokenizer = None
        self.model = None

    def load(self) -> None:
        """Loads tokenizer and model weights into memory."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.bfloat16 if self.torch_dtype_str == "bfloat16" else torch.float16
        tokenizer_source = self.adapter_dir if self.adapter_dir else self.base_model_id

        logger.info(f"Loading tokenizer from {tokenizer_source}...")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info(f"Loading base model {self.base_model_id} in {dtype}...")
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            dtype=dtype,
            device_map="auto" if self.device == "cuda" and torch.cuda.is_available() else None,
            local_files_only=True,
        )

        if self.adapter_dir:
            from peft import PeftModel
            logger.info(f"Attaching LoRA adapter from {self.adapter_dir}...")
            self.model = PeftModel.from_pretrained(base_model, self.adapter_dir, is_trainable=False)
        else:
            self.model = base_model

        self.model.eval()
        logger.info(f"Backend '{self.name}' successfully loaded in evaluation mode.")

    def unload(self) -> None:
        """Unloads model and tokenizer, flushing CUDA cache."""
        import torch
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info(f"Backend '{self.name}' unloaded and GPU cache emptied.")

    def predict(self, query_text: str, record_id: str) -> PredictionResult:
        if self.model is None or self.tokenizer is None:
            self.load()

        import torch

        # Format input using identical chat prompt structure used in Stage A training
        formatted_input = f"Farmer Query: {query_text}" if not query_text.startswith("Farmer Query:") else query_text
        messages = [
            {"role": "system", "content": self.system_instruction},
            {"role": "user", "content": formatted_input},
        ]
        prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                )
            gen_tokens = outputs[0][inputs["input_ids"].shape[1] :]
            raw_response = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        except Exception as e:
            logger.error(f"Inference error on record {record_id}: {str(e)}")
            return PredictionResult(
                record_id=record_id,
                query_text=query_text,
                backend_name=self.name,
                raw_response="",
                parsed_json=None,
                is_valid_json=False,
                error_reason=f"RuntimeGenerationError: {str(e)}",
                predicted_crop=None,
                predicted_category="unknown",
                predicted_entity=None,
            )

        parsed_data, is_valid, err_reason = parse_model_prediction(raw_response)

        pred_crop = None
        pred_cat = "unknown"
        pred_entity = None

        if is_valid and parsed_data:
            pred_crop = normalize_crop_prediction(parsed_data.get("crop"))
            pred_cat = normalize_category_prediction(parsed_data.get("query_category"))
            pred_entity = parsed_data.get("specific_entity")

        return PredictionResult(
            record_id=record_id,
            query_text=query_text,
            backend_name=self.name,
            raw_response=raw_response,
            parsed_json=parsed_data,
            is_valid_json=is_valid,
            error_reason=err_reason,
            predicted_crop=pred_crop,
            predicted_category=pred_cat,
            predicted_entity=pred_entity,
        )
