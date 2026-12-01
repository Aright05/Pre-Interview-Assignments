# Data Directory Guide

This directory stores agricultural datasets, official institutional reference documents, provenance metadata, and derived training/evaluation artifacts for the **Offline Multilingual Agriculture Assistant**.

> **Important Safety & Git Tracking Rule:** Raw datasets (`data/raw/`), interim files (`data/interim/`), processed splits (`data/processed/`), and external downloads (`data/external/`) are excluded from Git via `.gitignore`. Only `data/README.md` and `data/metadata/data_sources.csv` are tracked in Git. Never commit `data/raw/kcc/kcc_dataset.csv`, never edit raw files in place, and never treat historical KCC answers as verified current agronomic advice.

---

## 1. Dataset Sources Overview

All dataset and document provenance is recorded in [data_sources.csv](metadata/data_sources.csv).

| Source | Category | Status in Local Workspace | Role in Project |
| :--- | :--- | :--- | :--- |
| **Kisan Call Centre (KCC)** (`data.gov.in` catalog `6622307`) | Farmer Query Logs | **Downloaded locally** (`data/raw/kcc/kcc_dataset.csv`) | **Task 1** (noisy farmer questions, `Crop`, `Category`, `QueryType`) and preprocessing/sampling |
| **ICAR & SAU/KVK Advisories** (`ICAR-IIWBR`, `ICAR-CICR`, `ICAR-CIARI`, `JAU`, `MPKV`) | Official Advisories & Packages of Practices | **8 local files** (5 PDFs, 3 TXTs) in `data/raw/agricultural_documents/` | **Task 2** source-grounded knowledge base for offline RAG retrieval |
| **AI4Bharat IndicCorp, IndicTrans2 & Google Dakshina** | Language & Transliteration Resources | **Deferred / Not downloaded** (`NOT_DOWNLOADED`) | Reference entries only; bulk downloads were deferred and not integrated |

---

## 2. Dataset Purpose

- **Task 1 (Farmer Query Understanding):** Sample and clean real-world noisy, unpunctuated farmer queries across Hindi, Gujarati, Marathi, and Roman-mixed scripts to train and evaluate structured intent extraction (`crop`, `query_category`, `specific_entity`).
- **Task 2 (Source-Grounded Answer Generation):** Ground responses strictly in official ICAR and SAU/KVK extension publications so answers remain concise (`<= 80` words), cite verified sources, and abstain safely when evidence is missing or restricted.

---

## 3. Directory Organization

```text
data/
|-- raw/
|   |-- kcc/
|   |   \-- kcc_dataset.csv          # Local KCC CSV (42,148,311 rows, 13 cols, ~7.44 GB; gitignored)
|   |-- agricultural_documents/      # 8 local reference files (5 PDFs, 3 TXTs; gitignored)
|   \-- language_resources/          # Empty (IndicCorp/IndicTrans2/Dakshina downloads deferred)
|-- interim/                         # Phase 3 outputs (kcc_inspected.csv, kcc_deduplicated.csv, etc.; gitignored)
|-- processed/
|   |-- query_parser/                # Train / validation / test CSV splits (gitignored)
|   |-- sft/                         # Stage A SFT JSONL splits and metadata (gitignored)
|   \-- sft_v2/                      # Remediated Stage A SFT JSONL splits and metadata (gitignored)
|-- external/                        # Optional external reference files (empty; gitignored)
|-- metadata/
|   \-- data_sources.csv             # Master provenance registry (tracked in Git)
\-- README.md                        # Data directory documentation (tracked in Git)
```

---

## 4. Verified Local Dataset & Document Inventory

### A. Kisan Call Centre (KCC) Dataset

- **Local Path:** `data/raw/kcc/kcc_dataset.csv`
- **Verification Status:** `VERIFIED_PRESENT` (downloaded `2026-11-29`)
- **Dimensions & Size:** **42,148,311 rows**, **13 columns**, UTF-8, approximately **7.44 GB** (`7,803,240,367` bytes)
- **Licence:** Government Open Data License - India (`GODL`)
- **Primary Source:** Ministry of Agriculture and Farmers Welfare via Data.gov.in OGD India (`https://data.gov.in/datasets_webservices/datasets/6622307`). *(Note: The AIKosh entry `https://aikosh.indiaai.gov.in/home/datasets/details/kisan_call_centre_kcc_transcripts_of_farmers_queries_and_answers.html` is an external catalog link with `0` hosted file versions.)*
- **Git Status:** Excluded from Git due to its size and potential personal information (PII).

### B. Agricultural Reference Documents (`data/raw/agricultural_documents/`)

There are **8 files** in the local workspace (**5 PDF files** and **3 TXT files**) covering **wheat**, **cotton**, and **vegetable cultivation**:

| File Name | Format | Language | Organization | Source URL | Licence Status |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `icar_iiwbr_wheat_advisory_nov2026_en.pdf` | PDF | English | ICAR-IIWBR | `https://iiwbr.org.in/wp-content/uploads/2026/11/Advisory-16-30-November-2026-english.pdf` | `UNKNOWN` |
| `icar_iiwbr_wheat_advisory_nov2026_hi.pdf` | PDF | Hindi | ICAR-IIWBR | `https://iiwbr.org.in/wp-content/uploads/2026/11/Advisory-16-30-November-2026-hindi.pdf` | `UNKNOWN` |
| `icar_iiwbr_eb52_wheat_cultivation_pocket_guide.pdf` | PDF | English | ICAR-IIWBR | `https://iiwbr.org.in/wp-content/uploads/2023/08/EB-52-Wheat-Cultivation-in-India-Pocket-Guide.pdf` | `UNKNOWN` |
| `icar_cicr_cotton_technologies.pdf` | PDF | English | ICAR-CICR | `https://cicr.org.in/wp-content/uploads/2026/01/CICR-Technologies.pdf` | `UNKNOWN` |
| `icar_ciari_pop_vegetable_cultivation.pdf` | PDF | English | ICAR-CIARI | `https://ciari.res.in/assets/pdf/pop/pop_veg_culti.pdf` | `UNKNOWN` |
| `icar_iiwbr_wheat_advisory_nov2026_hi.txt` | TXT | Hindi | ICAR-IIWBR | `https://iiwbr.org.in/wp-content/uploads/2026/11/Advisory-16-30-November-2026-hindi.pdf` | `UNKNOWN / redistribution not verified` |
| `jau_kvk_cotton_advisory_gu.txt` | TXT | Gujarati | JAU & ICAR-KVK Gujarat | `https://jau.in` (Directorate of Extension Education & ICAR-KVK) | `UNKNOWN / redistribution not verified` |
| `mpkv_kvk_wheat_cultivation_mr.txt` | TXT | Marathi | MPKV Rahuri & ICAR-KVK | `https://mpkv.ac.in` (Directorate of Extension Education) | `UNKNOWN / redistribution not verified` |

> **Important Note on Clone & Redistribution:** Because `data/raw/` is excluded from Git, **a fresh Git clone does not include the RAG corpus or the KCC CSV**. In `data/metadata/data_sources.csv`, all 5 ICAR PDFs have their licence recorded as `UNKNOWN`, and the 3 TXT extension files only carry descriptive labels (`Government Open Data / Public Domain Advisory` and `Government Extension Educational Material`) without an independently verified open redistribution licence (`UNKNOWN / redistribution not verified`). No permission to redistribute any of these agricultural documents is claimed. Users running from a fresh clone must obtain the original documents directly from their official institutional sources before running the RAG pipeline.

### C. Language Resources (Deferred)

- **AI4Bharat IndicCorp / IndicCorpV2** (`AI4BHARAT_INDICCORP`, `https://ai4bharat.iitm.ac.in/`): `NOT_DOWNLOADED` (`DEFERRED_LARGE_FILE`)
- **AI4Bharat IndicTrans2** (`AI4BHARAT_INDICTRANS2`, `https://github.com/AI4Bharat/IndicTrans2`): `NOT_DOWNLOADED` (`DEFERRED_LARGE_FILE`)
- **Google Dakshina v1.0** (`GOOGLE_DAKSHINA`, `https://github.com/google-research-datasets/dakshina`): `NOT_DOWNLOADED` (`DEFERRED_LARGE_FILE`)

These resources were not downloaded or integrated into the project.

---

## 5. Reproduction Instructions (Fresh Clone)

If you are setting up the repository from a fresh Git clone where gitignored `data/raw/` files are absent:

### A. Obtain the KCC Dataset
1. Visit the official Data.gov.in dataset page: `https://data.gov.in/datasets_webservices/datasets/6622307`.
2. Sign in or complete any required portal verification/API registration and download the CSV file.
3. Place the unmodified CSV at `data/raw/kcc/kcc_dataset.csv`.
4. Inspect the file read-only without modifying it:
   ```powershell
   .venv\Scripts\python.exe scripts/inspect_kcc_dataset.py data/raw/kcc/kcc_dataset.csv
   ```

### B. Obtain the Agricultural Reference Documents
1. Download the 5 ICAR PDFs from the institutional URLs listed in Section 4B and `data/metadata/data_sources.csv`, saving them under `data/raw/agricultural_documents/` with the exact filenames listed in Section 4B.
2. Obtain the corresponding native-language extension advisories (`icar_iiwbr_wheat_advisory_nov2026_hi.txt`, `jau_kvk_cotton_advisory_gu.txt`, `mpkv_kvk_wheat_cultivation_mr.txt`) from their respective institutional sources (`ICAR-IIWBR`, `JAU & ICAR-KVK Gujarat`, and `MPKV Rahuri & ICAR-KVK`) and place them in `data/raw/agricultural_documents/`.
3. Verify document loading and run the offline RAG pipeline:
   ```powershell
   .venv\Scripts\python.exe scripts/run_rag_pipeline.py
   ```

---

## 6. Licence Summary

- **Kisan Call Centre (`KCC_OGD_6622307`):** Government Open Data License - India (`GODL`)
- **ICAR PDFs (`ICAR-IIWBR`, `ICAR-CICR`, `ICAR-CIARI`):** `UNKNOWN` in `data/metadata/data_sources.csv` (explicit redistribution permission is not verified or claimed)
- **Agricultural Extension TXT Files (`icar_iiwbr_wheat_advisory_nov2026_hi.txt`, `jau_kvk_cotton_advisory_gu.txt`, `mpkv_kvk_wheat_cultivation_mr.txt`):** `UNKNOWN / redistribution not verified` (metadata notes institutional educational/advisory origin without an explicit machine-readable redistribution licence)
- **Deferred External Language Resources (not downloaded):** `CC0` (`IndicCorpV2`), `MIT License` (`IndicTrans2`), `CC BY-SA 4.0` (`Dakshina`)

---

## 7. Data-Quality, Privacy & Git Exclusion Rules

- **Privacy Warning (No PII Exposure):** Never publish, commit, or expose farmer names, phone numbers, addresses, or other personal information that may appear in raw query logs.
- **Git Exclusions:** `data/raw/`, `data/interim/`, `data/processed/`, and `data/external/` are excluded via `.gitignore`. `data/raw/kcc/kcc_dataset.csv` must **never** be committed. Only `data/README.md` and `data/metadata/data_sources.csv` remain tracked.
- **Do Not Trust Raw KCC Answers Blindly:** Historical `KccAns` entries may contain outdated chemical dosages or restricted substances. Never treat raw KCC answers as verified current agronomic advice.
- **Keep Splits Separated & Raw Files Immutable:** Never overwrite files in `data/raw/`, and never mix training, validation, or protected evaluation sets.
