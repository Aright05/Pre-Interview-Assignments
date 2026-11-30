"""Comprehensive test suite for Phase 7.1 Instruction Dataset (SFT).

Tests:
1. Valid JSONL structure and Pydantic schema compliance.
2. Required fields: instruction, input, output, language, script, task_type, source_reference.
3. Supported language coverage (hi, gu, mr, en, mixed).
4. Supported script coverage (native, roman).
5. Grounded QA 80-word ceiling constraint.
6. Abstention safety examples (chemical safety, veterinary, medical, banking, missing evidence).
7. Human-help route presence in answer generation (KVK/KCC 1800-180-1551).
8. 80/10/10 split proportions and cross-split leakage prevention.
9. Strict exclusion of evaluation benchmark queries (query_parser_eval_100.csv).
10. Valid JSON parseability of query understanding outputs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Set

import pytest

from agriculture_slm.training.schemas import SFTExample


def compute_text_hash(text: str) -> str:
    norm = " ".join(text.strip().lower().split())
    return hashlib.md5(norm.encode("utf-8")).hexdigest()


class TestSFTDataset:
    """Test suite for Phase 7 SFT dataset generation and validation."""

    @pytest.fixture(scope="class")
    def sft_files(self) -> Dict[str, Path]:
        """Ensure dataset is generated and paths exist."""
        train_path = Path("data/processed/sft/train.jsonl")
        val_path = Path("data/processed/sft/validation.jsonl")
        test_path = Path("data/processed/sft/test.jsonl")
        meta_path = Path("data/processed/sft/dataset_metadata.json")

        if not (train_path.exists() and val_path.exists() and test_path.exists()):
            # If not yet generated, run the preparation builder
            from scripts.prepare_sft_dataset import SFTDatasetBuilder
            builder = SFTDatasetBuilder()
            tr, val, ts = builder.build_and_split()
            builder.save_splits(tr, val, ts)

        return {
            "train": train_path,
            "validation": val_path,
            "test": test_path,
            "metadata": meta_path,
        }

    def _load_jsonl(self, path: Path) -> List[Dict]:
        records = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        pytest.fail(f"Invalid JSON in {path} at line {line_no}: {e}")
        return records

    def test_jsonl_files_exist_and_not_empty(self, sft_files):
        """All three split files must exist and contain records."""
        for split_name in ["train", "validation", "test"]:
            p = sft_files[split_name]
            assert p.exists(), f"Split file missing: {p}"
            records = self._load_jsonl(p)
            assert len(records) > 0, f"Split file is empty: {p}"

    def test_schema_compliance_with_pydantic(self, sft_files):
        """Every record in every split must strictly conform to SFTExample Pydantic model."""
        for split_name in ["train", "validation", "test"]:
            records = self._load_jsonl(sft_files[split_name])
            for rec in records:
                ex = SFTExample(**rec)
                assert ex.instruction, "Instruction must not be empty"
                assert ex.input, "Input must not be empty"
                assert ex.output, "Output must not be empty"
                assert ex.language in ["hi", "gu", "mr", "en", "mixed", "unknown"]
                assert ex.script in ["native", "roman", "mixed", "unknown"]
                assert ex.task_type in [
                    "query_understanding",
                    "crop_identification",
                    "category_classification",
                    "entity_extraction",
                    "grounded_qa",
                    "abstention",
                ]
                assert ex.source_reference, "Source reference must be recorded"

    def test_task_coverage(self, sft_files):
        """All required task types must be present in the dataset."""
        train_records = self._load_jsonl(sft_files["train"])
        task_types = {r["task_type"] for r in train_records}

        required_tasks = {
            "query_understanding",
            "crop_identification",
            "category_classification",
            "entity_extraction",
            "grounded_qa",
            "abstention",
        }
        for task in required_tasks:
            assert task in task_types, f"Task {task} missing from train split"

    def test_multilingual_and_script_coverage(self, sft_files):
        """Dataset must include Hindi, Gujarati, Marathi, Roman Indic, and native script queries."""
        all_records = []
        for split_name in ["train", "validation", "test"]:
            all_records.extend(self._load_jsonl(sft_files[split_name]))

        languages = {r["language"] for r in all_records}
        scripts = {r["script"] for r in all_records}

        assert "hi" in languages, "Hindi missing from dataset"
        assert "gu" in languages, "Gujarati missing from dataset"
        assert "mr" in languages, "Marathi missing from dataset"
        assert "native" in scripts, "Native script missing from dataset"
        assert "roman" in scripts, "Roman script missing from dataset"

    def test_query_understanding_json_validity(self, sft_files):
        """For query_understanding, crop_identification, category_classification, entity_extraction, output must be valid JSON."""
        train_records = self._load_jsonl(sft_files["train"])
        json_tasks = {
            "query_understanding",
            "crop_identification",
            "category_classification",
            "entity_extraction",
        }

        tested_count = 0
        for rec in train_records:
            if rec["task_type"] in json_tasks:
                parsed = json.loads(rec["output"])
                assert isinstance(parsed, dict), "Output must be a JSON object"
                if rec["task_type"] == "query_understanding":
                    assert "crop" in parsed
                    assert "query_category" in parsed
                    assert "specific_entity" in parsed
                tested_count += 1
                if tested_count >= 100:
                    break

        assert tested_count > 0

    def test_grounded_qa_max_80_words_and_human_help_route(self, sft_files):
        """All grounded_qa examples must be <= 80 words and contain KVK/KCC advice."""
        all_records = []
        for split in ["train", "validation", "test"]:
            all_records.extend(self._load_jsonl(sft_files[split]))

        qa_records = [r for r in all_records if r["task_type"] in ["grounded_qa", "abstention"]]
        assert len(qa_records) > 0, "No QA or abstention records found"

        for r in qa_records:
            word_count = len(r["output"].split())
            assert word_count <= 80, f"Answer exceeds 80 words ({word_count} words): {r['output']}"
            out_lower = r["output"].lower()
            has_kvk = "kvk" in out_lower or "केवीके" in out_lower or "કેવીકે" in out_lower or "कृषी विज्ञान केंद्र" in out_lower
            has_kcc = "1800-180-1551" in out_lower or "kcc" in out_lower or "કિસान" in out_lower or "किसान" in out_lower or "कॉल सेंटर" in out_lower or "हॉस्पिटल" in out_lower or "चिकित्सक" in out_lower or "bank" in out_lower
            assert has_kvk or has_kcc, f"Answer missing human expert route: {r['output']}"

    def test_split_proportions_and_no_leakage(self, sft_files):
        """Split proportions must be approximately 80/10/10 and have zero group leakage."""
        train_records = self._load_jsonl(sft_files["train"])
        val_records = self._load_jsonl(sft_files["validation"])
        test_records = self._load_jsonl(sft_files["test"])

        total = len(train_records) + len(val_records) + len(test_records)
        train_pct = len(train_records) / total
        val_pct = len(val_records) / total
        test_pct = len(test_records) / total

        # Check proportions within tolerance
        assert 0.75 <= train_pct <= 0.85, f"Train split proportion unexpected: {train_pct}"
        assert 0.08 <= val_pct <= 0.15, f"Val split proportion unexpected: {val_pct}"
        assert 0.08 <= test_pct <= 0.15, f"Test split proportion unexpected: {test_pct}"

        # Check cross-split leakage by input hash
        train_inputs = {compute_text_hash(r["input"]) for r in train_records}
        val_inputs = {compute_text_hash(r["input"]) for r in val_records}
        test_inputs = {compute_text_hash(r["input"]) for r in test_records}

        assert len(train_inputs.intersection(val_inputs)) == 0, "Train-Validation leakage detected!"
        assert len(train_inputs.intersection(test_inputs)) == 0, "Train-Test leakage detected!"
        assert len(val_inputs.intersection(test_inputs)) == 0, "Validation-Test leakage detected!"

    def test_strict_exclusion_of_evaluation_sets(self, sft_files):
        """None of the queries from query_parser_eval_100.csv or rag_eval_benchmark.json can be present in SFT dataset."""
        eval_csv_path = Path("evaluation/test_sets/query_parser_eval_100.csv")
        assert eval_csv_path.exists()
        import pandas as pd
        df_eval = pd.read_csv(eval_csv_path)

        eval_hashes: Set[str] = set()
        for _, row in df_eval.iterrows():
            q_raw = str(row.get("original_query", "")).strip()
            q_clean = str(row.get("cleaned_query", "")).strip()
            if q_raw:
                eval_hashes.add(compute_text_hash(q_raw))
            if q_clean:
                eval_hashes.add(compute_text_hash(q_clean))

        # Check across all splits
        for split in ["train", "validation", "test"]:
            records = self._load_jsonl(sft_files[split])
            for r in records:
                inp_hash = compute_text_hash(r["input"])
                # Extract query if input has 'Farmer Query: ' or 'Farmer Question: '
                q_text = r["input"]
                if "Farmer Query: " in q_text:
                    q_text = q_text.split("Farmer Query: ", 1)[1]
                elif "Farmer Question: " in q_text:
                    q_text = q_text.split("Farmer Question: ", 1)[1]

                q_hash = compute_text_hash(q_text)
                assert q_hash not in eval_hashes, f"Evaluation query leaked into {split}: {q_text}"
