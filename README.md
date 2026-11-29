# Offline Multilingual Agriculture Assistant Using Small Language Models (SLMs)

> Joint Campus Recruitment: Pre-Interview Assignments for Shortlisting - Swami Vivekananda Group of Institutes (SVGI)

## 1. Project Introduction

The **Offline Multilingual Agriculture Assistant** is a lightweight, privacy-preserving advisory system powered by Small Language Models (SLMs). It is designed to operate completely offline during inference so that agricultural extension workers and farmers can receive reliable crop guidance without internet connectivity or paid cloud APIs.

## 2. Problem Statement

Rural farmers frequently ask agricultural questions using noisy, unpunctuated text in regional languages—including **Hindi**, **Gujarati**, **Marathi**, and **Roman-script mixed-language** queries (e.g., Hinglish). Existing cloud-based LLM solutions face three major barriers in rural contexts:

1. Unreliable or absent internet connectivity in the field.
2. High latency, privacy concerns, and recurring API costs.
3. Hallucinated recommendations that are not grounded in verified agricultural guidance.

## 3. Project Objectives

The system addresses two core NLP tasks using locally runnable SLMs (<= 1.5B parameters preferred, <= 8 GB GPU memory):

- **Task 1 — Farmer Query Understanding:** Parse noisy, unpunctuated farmer queries in native or Roman scripts to extract `crop`, `query_category`, and `specific_entity` as structured JSON.
- **Task 2 — Source-Grounded Answer Generation:** Given a farmer question and a retrieved agricultural reference snippet, generate an answer in the question's language within **80 words**, strictly grounded in the source, abstaining when evidence is insufficient, and always including human-help pathways such as **Krishi Vigyan Kendra (KVK)** or the **Kisan Call Centre (1800-180-1551)**.

## 4. Main Features

- **Multilingual & Multi-Script Support:** Hindi, Gujarati, and Marathi in both native (Devanagari / Gujarati) and Roman-mixed scripts.
- **Offline-First Inference:** Zero dependency on external APIs or internet access at inference time.
- **Resource-Efficient Fine-Tuning:** Configured for <= 1.5B SLMs with 4-bit/8-bit quantization and LoRA/QLoRA adapters within an 8 GB VRAM budget.
- **Local Vector Retrieval:** Dense retrieval over verified agricultural documents using Sentence Transformers and FAISS.
- **Safety & Abstention Guardrails:** Refuses unsupported claims and directs farmers to KVK or Kisan Call Centre when source coverage is missing or insufficient.

## 5. Technology Stack

- **Language:** Python 3.11
- **Deep Learning & SLM Fine-Tuning:** PyTorch, Hugging Face Transformers, Hugging Face Datasets, PEFT (LoRA/QLoRA)
- **Retrieval:** Sentence Transformers, FAISS (`faiss-cpu`)
- **Data & ML Utilities:** Pandas, NumPy, Scikit-learn
- **Validation & Config:** Pydantic, PyYAML
- **Application UI:** Streamlit
- **Testing & Verification:** Pytest

## 6. Project Architecture

```text
Farmer Query (Hindi / Gujarati / Marathi / Roman-mixed)
        │
        ▼
[Preprocessing & Script Normalization]  (src/agriculture_slm/preprocessing)
        │
        ▼
[Task 1: Query Parser -> JSON]          (src/agriculture_slm/query_parser)
        │   {crop, query_category, specific_entity}
        ▼
[Offline FAISS Retrieval]               (src/agriculture_slm/retrieval)
        │   Top-k verified agricultural snippets
        ▼
[Task 2: Source-Grounded SLM Generator] (src/agriculture_slm/answer_generation)
        │   <= 80 words, same language as query
        ▼
[Safety & Abstention Gate]              (src/agriculture_slm/safety)
        │   Grounds claims / Abstains + KVK & Kisan Call Centre info
        ▼
[Streamlit Offline UI / CLI Demo]       (app/, demo.py)
```

## 7. Folder Structure

```text
Pre-Interview Assignments/
├── .gitattributes
├── .gitignore
├── .env.example
├── README.md
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── demo.py
├── configs/
│   ├── config.yaml
│   ├── model_config.yaml
│   └── data_config.yaml
├── data/
│   ├── README.md
│   ├── raw/
│   │   ├── kcc/
│   │   ├── agricultural_documents/
│   │   └── language_resources/
│   ├── interim/
│   ├── processed/
│   └── external/
├── notebooks/
├── src/
│   └── agriculture_slm/
│       ├── __init__.py
│       ├── preprocessing/__init__.py
│       ├── query_parser/__init__.py
│       ├── retrieval/__init__.py
│       ├── answer_generation/__init__.py
│       ├── safety/__init__.py
│       ├── evaluation/__init__.py
│       └── utils/__init__.py
├── scripts/
│   ├── check_environment.py
│   └── verify_project.py
├── tests/
│   ├── __init__.py
│   └── test_project_setup.py
├── models/
│   ├── base/
│   ├── adapters/
│   └── quantized/
├── evaluation/
│   ├── test_sets/
│   ├── results/
│   └── reports/
├── reports/
└── app/
    └── __init__.py
```

## 8. Installation Instructions for Windows

Ensure **Python 3.11 (64-bit)** and **Git** are installed on your Windows machine. Open **Windows PowerShell** and navigate to the project root:

```powershell
cd "D:\study\interview\Pre-Interview Assignments"
```

Create a Python 3.11 virtual environment (use `py -3.11` if multiple Python versions are installed):

```powershell
py -3.11 -m venv .venv
```

## 9. Virtual Environment Activation

Activate the virtual environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, allow local scripts for the current session:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

## 10. Dependency Installation

Upgrade `pip` and install the core and development dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Optional: copy `.env.example` to `.env` for local offline environment flags:

```powershell
Copy-Item .env.example .env
```

## 11. How to Run Project Verification and Pipelines

### Full Test Suite (57 Unit & Integration Tests)
```powershell
python -m pytest -v
```

### Task 1: Farmer Query Understanding (Phase 5)
```powershell
python scripts/evaluate_query_parser.py
```

### Task 2: Source-Grounded Agricultural RAG (Phase 6)
Query the offline assistant with any farmer question across Hindi, Gujarati, Marathi, Roman scripts, or English:
```powershell
# Hindi Example
python scripts/run_rag_pipeline.py --query "मेरे गेहूं में पहली सिंचाई कब करनी चाहिए?"

# Gujarati Example
python scripts/run_rag_pipeline.py --query "મારા કપાસના પાકમાં ગુલાબી ઈયળ માટે શું કરવું?"

# Marathi Example
python scripts/run_rag_pipeline.py --query "माझ्या गव्हाला पाणी किती आणि कधी द्यावे?"

# English Grounded Example
python scripts/run_rag_pipeline.py --query "When should the first irrigation be applied in wheat?"

# Safety Abstention Example (Banned Chemical)
python scripts/run_rag_pipeline.py --query "What is the recommended dose of endosulfan for vegetables?"
```

### Run RAG Benchmark Evaluation (Phase 6)
```powershell
python scripts/evaluate_rag.py
```

## 12. Development Phases

- **Phase 1:** Project foundation, folder hierarchy, configuration schema, and test setup. *(Completed)*
- **Phase 2:** Public agricultural dataset collection (KCC records, ICAR extension advisories, language resources), provenance tracking, and metadata audit. *(Completed)*
- **Phase 3:** Data cleaning, three-level deduplication, leakage-free 80/10/10 splitting, and quality analysis report. *(Completed)*
- **Phase 4:** Multilingual text preprocessing pipeline for Hindi, Gujarati, Marathi, Roman Indic, code-mixed, and edge-case queries with non-destructive normalization and script/language detection. *(Completed)*
- **Phase 5:** Agriculture query understanding and classification (Task 1): multilingual crop extraction, 12-class taxonomy mapping, specific entity extraction, Pydantic schema validation, and real-data evaluation pipeline. *(Completed)*
- **Phase 6:** Source-Based Agricultural Answer Generation using RAG (Task 2): PDF/text document parsing, chunking with deduplication, BM25 retrieval with bidirectional inverted synonym expansion, agricultural safety guard (CIBRC compliance), strict $\le 80$ words grounded generation, and 25-query multilingual evaluation benchmark. *(Completed)*
- **Phase 7:** Fine-tuning SLM adapters (<= 1.5B parameters), Streamlit offline UI integration, and final recruitment packaging. *(Awaiting user approval)*
