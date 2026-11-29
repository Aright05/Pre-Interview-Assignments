"""Pytest verification tests for Phase 1 project setup."""

from __future__ import annotations

from pathlib import Path
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_yaml(path: Path) -> dict:
    """Load and return a YAML mapping from the given file path."""
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict), f"Expected YAML dictionary in {path}"
    return data


def test_configuration_files_exist() -> None:
    """Verify that all required YAML configuration files exist."""
    expected_configs = [
        CONFIG_DIR / "config.yaml",
        CONFIG_DIR / "model_config.yaml",
        CONFIG_DIR / "data_config.yaml",
    ]
    for config_path in expected_configs:
        assert config_path.is_file(), f"Missing configuration file: {config_path}"


def test_required_directories_exist() -> None:
    """Verify that the core project directories exist."""
    required_dirs = [
        "configs",
        "data/raw/kcc",
        "data/raw/agricultural_documents",
        "data/raw/language_resources",
        "data/interim",
        "data/processed",
        "data/external",
        "notebooks",
        "src/agriculture_slm/preprocessing",
        "src/agriculture_slm/query_parser",
        "src/agriculture_slm/retrieval",
        "src/agriculture_slm/answer_generation",
        "src/agriculture_slm/safety",
        "src/agriculture_slm/evaluation",
        "src/agriculture_slm/utils",
        "scripts",
        "tests",
        "models/base",
        "models/adapters",
        "models/quantized",
        "evaluation/test_sets",
        "evaluation/results",
        "evaluation/reports",
        "reports",
        "app",
    ]
    for rel_dir in required_dirs:
        assert (PROJECT_ROOT / rel_dir).is_dir(), f"Missing directory: {rel_dir}"


def test_supported_languages_configured_correctly() -> None:
    """Verify Hindi, Gujarati, Marathi, and Native/Roman scripts are configured."""
    config = load_yaml(CONFIG_DIR / "config.yaml")
    languages_cfg = config.get("languages", {})

    supported = {lang.lower() for lang in languages_cfg.get("supported", [])}
    assert supported == {"hindi", "gujarati", "marathi"}

    scripts = {script.lower() for script in languages_cfg.get("supported_scripts", [])}
    assert {"native", "roman"}.issubset(scripts)


def test_max_answer_length_is_80_words() -> None:
    """Verify that Task 2 maximum answer length is strictly 80 words."""
    config = load_yaml(CONFIG_DIR / "config.yaml")
    max_words = (
        config.get("tasks", {})
        .get("answer_generation", {})
        .get("max_answer_words")
    )
    assert max_words == 80


def test_offline_and_model_constraints_configured() -> None:
    """Verify offline mode and hardware/model constraint placeholders."""
    config = load_yaml(CONFIG_DIR / "config.yaml")
    model_config = load_yaml(CONFIG_DIR / "model_config.yaml")

    assert config.get("runtime", {}).get("offline_mode") is True
    assert model_config.get("base_model", {}).get("max_parameters_billions") <= 1.5
    assert model_config.get("hardware_constraints", {}).get("max_gpu_memory_gb") <= 8
    assert set(model_config.get("quantization", {}).get("supported_bits", [])) == {4, 8}
