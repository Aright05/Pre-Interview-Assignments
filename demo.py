"""Phase 1 demo entry point for the Offline Multilingual Agriculture Assistant.

Reads the project configuration and prints the current setup summary without
downloading or loading any language models.
"""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_project_config(config_path: Path) -> dict:
    """Load the YAML configuration file if PyYAML is installed."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to load configuration files. "
            "Install dependencies via: pip install -r requirements.txt"
        ) from exc

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")
    return data


def main() -> int:
    """Display Phase 1 configuration summary and readiness status."""
    try:
        config = load_project_config(CONFIG_PATH)
    except Exception as exc:
        print(f"[ERROR] Could not initialize demo: {exc}")
        return 1

    project = config.get("project", {})
    languages = config.get("languages", {})
    runtime = config.get("runtime", {})
    answer_cfg = config.get("tasks", {}).get("answer_generation", {})

    print("=" * 64)
    print(f"{project.get('name', 'Agriculture SLM')} (v{project.get('version', '0.1.0')})")
    print(f"Current Phase: {project.get('phase', 'phase-1-setup')}")
    print("=" * 64)
    print(f"Supported Languages : {', '.join(languages.get('supported', []))}")
    print(f"Supported Scripts   : {', '.join(languages.get('supported_scripts', []))}")
    print(f"Offline Mode        : {runtime.get('offline_mode', True)}")
    print(f"Max Answer Length   : {answer_cfg.get('max_answer_words', 80)} words")
    print("-" * 64)
    print("Phase 1 setup complete. Model inference and retrieval will be")
    print("enabled in subsequent phases after dataset preparation and training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
