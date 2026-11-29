# Data Directory Guide

This directory stores public agricultural datasets, official ICAR reference documents, language resources, and dataset provenance metadata for the **Offline Multilingual Agriculture Assistant**.

> **Important Safety Rule:** Raw data files, interim data, processed splits, and external downloads are excluded from Git via `.gitignore` (while `data/README.md` and `data/metadata/data_sources.csv` track provenance). Never edit raw files in place, never invent records, and never assume raw KCC answers are verified current guidance.

---

## 1. Dataset Sources

| Source | Category | Role in Project |
| :--- | :--- | :--- |
| **Kisan Call Centre (KCC)** (`data.gov.in` catalog `6622307` / AIKosh) | Farmer Query Logs | **Task 1** (noisy farmer questions, `Crop`, `Category`, `QueryType`) and baseline analysis |
| **ICAR Institutes** (`ICAR-IIWBR`, `ICAR-CICR`, `ICAR-CIARI`) | Official Advisories & Package of Practices | **Task 2** verified source-grounded knowledge base for retrieval |
| **AI4Bharat IndicCorp, IndicTrans2 & Google Dakshina** | Language & Transliteration Resources | Reference resources for Hindi, Gujarati, Marathi, and Roman-script handling (deferred from bulk download in Phase 2) |

---

## 2. Dataset Purpose

- **Task 1 (Farmer Query Understanding):** Learn real-world noisy, unpunctuated agricultural query patterns across Hindi, Gujarati, Marathi, and Roman-mixed scripts to extract `crop`, `query_category`, and `specific_entity`.
- **Task 2 (Source-Grounded Answer Generation):** Ground generated responses strictly in official ICAR/SAU/KVK publications so answers stay accurate, concise (`<= 80` words), and never hallucinate unverified recommendations.

---

## 3. Directory Organization

```text
data/
├── raw/
│   ├── kcc/                     # Unmodified KCC CSV files (place manually downloaded CSVs here)
│   ├── agricultural_documents/  # Official ICAR / SAU / KVK PDFs and documents
│   └── language_resources/      # Small selective transliteration lexicons (if added in Phase 3)
├── interim/                     # Cleaned, deduplicated, and flagged intermediate artifacts (Phase 3+)
├── processed/                   # Train / validation / test splits and retrieval chunks (Phase 3+)
├── external/                    # Optional external public reference files
├── metadata/
│   └── data_sources.csv         # Master provenance registry for every dataset/document
└── README.md
```

---

## 4. Download Instructions

### A. Kisan Call Centre (KCC) — Manual Download Required

Direct unauthenticated automated CSV download from `data.gov.in` is gated by interactive portal navigation, CAPTCHA verification, or user API key registration, and AIKosh links externally to `data.gov.in` without hosting downloadable files directly.

**Step-by-step manual download:**

1. Open the official dataset page in your browser:
   - `https://data.gov.in/datasets_webservices/datasets/6622307`
   - Or search `"Kisan Call Centre"` at `https://www.data.gov.in/`.
2. Sign in or register for a free OGD India account if prompted, or complete the portal verification.
3. Under **Resources / Download**, select **CSV** format and download the state/year files (prioritizing Hindi, Gujarati, and Marathi-speaking states such as Uttar Pradesh, Madhya Pradesh, Bihar, Rajasthan, Gujarat, and Maharashtra).
4. Move the unmodified CSV files into `data/raw/kcc/`.
5. Inspect the raw CSV without modifying it:
   ```powershell
   python scripts/inspect_kcc_dataset.py data/raw/kcc/<your_file>.csv
   ```
6. Update the `KCC_OGD_6622307` entry (or add per-file rows) in `data/metadata/data_sources.csv` with the exact download date and record count.

*(Alternative via official OGD API)*: Register on `https://www.data.gov.in/`, generate an API key from your profile dashboard, and export records via the official catalog API into `data/raw/kcc/`.

### B. Official ICAR Agricultural Documents (Already Downloaded)

Five official ICAR PDFs covering **Wheat** (English & Hindi), **Cotton**, and **Vegetable Cultivation** have been downloaded directly into `data/raw/agricultural_documents/` and logged in `data/metadata/data_sources.csv`.

---

## 5. Licence Information

- **Kisan Call Centre (Data.gov.in):** Published under the **Government Open Data License – India (GODL)** (requires attribution to Ministry of Agriculture & Farmers Welfare, Government of India).
- **ICAR Documents (IIWBR, CICR, CIARI):** Explicit machine-readable licence tags are not stated on the source pages; recorded as `UNKNOWN` in `data/metadata/data_sources.csv` pending institutional verification for redistribution.
- **Dakshina:** `CC BY-SA 4.0`.
- **IndicCorpV2:** `CC0` (per public Hugging Face dataset card).
- **IndicTrans2:** `MIT License`.

---

## 6. Data-Quality Concerns & Safety Rules

- **Do not trust raw KCC answers blindly:** Historical `KccAns` entries may contain outdated chemical dosages, banned pesticides, or informal shorthand. Never treat unverified KCC answers as authoritative current advice.
- **Non-advisory filtering (Phase 3):** KCC logs include veterinary/livestock, financial/loan/PM-KISAN, and general non-crop queries. These must be flagged and excluded from agricultural crop advisory generation.
- **No PII exposure:** Do not expose farmer phone numbers, personal names, or identifying metadata if present in raw text.
- **Keep splits strictly separated:** Never mix training, validation, and test splits once created in `data/processed/`.
- **Keep raw files immutable:** Never overwrite or clean files inside `data/raw/`.

---

## 7. Dataset Status (End of Phase 2)

- **Official ICAR Agricultural Documents:** `5` PDFs downloaded and verified in `data/raw/agricultural_documents/` (`~4.29 MB` total).
- **Kisan Call Centre (KCC):** Investigated on Data.gov.in and AIKosh; `0` CSVs downloaded automatically due to portal login/CAPTCHA/API-key gating. Ready for manual placement in `data/raw/kcc/`.
- **Language Resources (IndicCorp, IndicTrans2, Dakshina):** Investigated and documented; bulk downloads (~2 GB+ tar/corpora) intentionally deferred to Phase 3.
