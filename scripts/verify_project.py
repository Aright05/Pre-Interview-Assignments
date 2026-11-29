"""Project structure and configuration verification script.

Verifies that all required Phase 1 directories, files, and YAML settings
are present and valid.
"""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DIRECTORIES = [
    "configs",
    "data",
    "data/raw",
    "data/raw/kcc",
    "data/raw/agricultural_documents",
    "data/raw/language_resources",
    "data/interim",
    "data/processed",
    "data/external",
    "notebooks",
    "src/agriculture_slm",
    "src/agriculture_slm/preprocessing",
    "src/agriculture_slm/query_parser",
    "src/agriculture_slm/retrieval",
    "src/agriculture_slm/answer_generation",
    "src/agriculture_slm/safety",
    "src/agriculture_slm/evaluation",
    "src/agriculture_slm/utils",
    "scripts",
    "tests",
    "models",
    "models/base",
    "models/adapters",
    "models/quantized",
    "evaluation",
    "evaluation/test_sets",
    "evaluation/results",
    "evaluation/reports",
    "reports",
    "app",
]

REQUIRED_FILES = [
    ".gitattributes",
    ".gitignore",
    ".env.example",
    "README.md",
    "requirements.txt",
    "requirements-dev.txt",
    "pyproject.toml",
    "demo.py",
    "configs/config.yaml",
    "configs/model_config.yaml",
    "configs/data_config.yaml",
    "data/README.md",
    "src/agriculture_slm/__init__.py",
    "src/agriculture_slm/preprocessing/__init__.py",
    "src/agriculture_slm/query_parser/__init__.py",
    "src/agriculture_slm/retrieval/__init__.py",
    "src/agriculture_slm/answer_generation/__init__.py",
    "src/agriculture_slm/safety/__init__.py",
    "src/agriculture_slm/evaluation/__init__.py",
    "src/agriculture_slm/utils/__init__.py",
    "scripts/check_environment.py",
    "scripts/verify_project.py",
    "tests/__init__.py",
    "tests/test_project_setup.py",
    "app/__init__.py",
]


def verify_paths() -> tuple[list[str], list[str]]:
    """Return lists of missing directories and missing files."""
    missing_dirs = [d for d in REQUIRED_DIRECTORIES if not (PROJECT_ROOT / d).is_dir()]
    missing_files = [f for f in REQUIRED_FILES if not (PROJECT_ROOT / f).is_file()]
    return missing_dirs, missing_files


def verify_yaml_configs() -> tuple[bool, list[str]]:
    """Validate YAML configuration files when PyYAML is available."""
    messages: list[str] = []
    try:
        import yaml
    except ImportError:
        messages.append("[WARN] PyYAML not installed; skipped YAML content parsing.")
        return True, messages

    config_files = [
        "configs/config.yaml",
        "configs/model_config.yaml",
        "configs/data_config.yaml",
    ]
    loaded: dict[str, dict] = {}
    for rel_path in config_files:
        full_path = PROJECT_ROOT / rel_path
        try:
            with full_path.open("r", encoding="utf-8") as handle:
                content = yaml.safe_load(handle)
            if not isinstance(content, dict):
                messages.append(f"[FAIL] {rel_path} did not parse into a YAML mapping.")
                return False, messages
            loaded[rel_path] = content
            messages.append(f"[OK]   Parsed {rel_path}")
        except Exception as exc:
            messages.append(f"[FAIL] Failed to parse {rel_path}: {exc}")
            return False, messages

    main_cfg = loaded["configs/config.yaml"]
    supported_langs = {
        lang.lower() for lang in main_cfg.get("languages", {}).get("supported", [])
    }
    expected_langs = {"hindi", "gujarati", "marathi"}
    if not expected_langs.issubset(supported_langs):
        messages.append(
            f"[FAIL] Missing required languages in config.yaml: {expected_langs - supported_langs}"
        )
        return False, messages

    max_words = (
        main_cfg.get("tasks", {})
        .get("answer_generation", {})
        .get("max_answer_words")
    )
    if max_words != 80:
        messages.append(f"[FAIL] Expected max_answer_words=80, found {max_words}")
        return False, messages

    messages.append("[OK]   Validated languages and 80-word answer limit in config.yaml")
    return True, messages


def main() -> int:
    """Run project layout and configuration checks."""
    print(f"Verifying project structure at: {PROJECT_ROOT}")
    print("=" * 72)

    missing_dirs, missing_files = verify_paths()

    if missing_dirs:
        for d in missing_dirs:
            print(f"[FAIL] Missing directory: {d}")
    else:
        print(f"[OK]   All {len(REQUIRED_DIRECTORIES)} required directories exist.")

    if missing_files:
        for f in missing_files:
            print(f"[FAIL] Missing file: {f}")
    else:
        print(f"[OK]   All {len(REQUIRED_FILES)} required files exist.")

    yaml_ok, yaml_messages = verify_yaml_configs()
    for msg in yaml_messages:
        print(msg)

    print("-" * 72)
    if missing_dirs or missing_files or not yaml_ok:
        print("Project verification FAILED.")
        return 1

    print("Project verification PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
