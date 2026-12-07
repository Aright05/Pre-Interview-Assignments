# Phase 3.2.4 – Bengali OCR Recovery (Local Experiment)

**Date:** December 7, 2026  
**Project:** Offline Multilingual Agriculture Assistant (`agriculture-slm`)  
**Input Files:**
- `data/raw/agricultural_documents/bengali/original/Aman-Dhaner-Rog-O-Paramarsha_UBKV.pdf`
- `data/raw/agricultural_documents/bengali/original/Advisory-for-Alur-Nabidhawa-_DPWS.pdf`

**Final Status:** **`OCR FAILED`** *(Stopped at Step 1 — Required Bengali OCR dependencies are missing; nothing was downloaded or installed automatically.)*

---

## 1. Step 1 – Environment Check Results

| Dependency | Status | Details / Path |
|:---|:---:|:---|
| **Tesseract Executable** | **Installed** | `C:\Program Files\Tesseract-OCR\tesseract.EXE` |
| **Bengali `ben.traineddata`** | **MISSING** | Expected at `C:\Program Files\Tesseract-OCR\tessdata\ben.traineddata`; `tesseract --list-langs` reports only `eng` and `osd` |
| **PyMuPDF (`pymupdf`)** | **Installed** | Version `2.2` (in `.venv`) |
| **Pillow (`PIL`)** | **Installed** | Version `11.3.0` (in `.venv`) |
| **`pytesseract`** | **MISSING** | Not installed in `.venv` |

---

## 2. OCR Configuration & Execution Status

- **Execution Halted at Step 1:** Per Phase 3.2.4 protocol (*"If Bengali OCR data is missing, stop and report the missing dependency. Do not install or download anything automatically"*), Steps 2–4 were not executed.
- **Output Text Files:** No files were created under `data/processed/bengali_ocr_local/` because no Bengali OCR could be run.
- **Extraction Quality / Unicode Statistics / Chemical & Dosage Verification:** **Not executed** (blocked on missing `ben.traineddata` and `pytesseract`).
- **Privacy & Production Safety:** Original PDFs, production RAG code, `data_sources.csv`, the Qwen LoRA adapter, training datasets, and the protected 25-query benchmark remain completely unmodified.

---

## 3. Manual Installation Steps Required to Unblock

1. **Install Bengali Tesseract Model (`ben.traineddata`):**
   - Download `ben.traineddata` from the official `tesseract-ocr/tessdata_best` (or `tesseract-ocr/tessdata_fast`) repository and place it at:
     `C:\Program Files\Tesseract-OCR\tessdata\ben.traineddata`
   - Verify with: `tesseract --list-langs` (must list `ben`).
2. **Install `pytesseract` in `.venv`:**
   - Run: `.venv\Scripts\pip.exe install pytesseract`
3. **Re-run Phase 3.2.4:** Once both dependencies are installed, render pages at 300 DPI, run `lang="ben"`, strip personal scientist phone numbers, and perform mandatory human verification of all chemical names, concentrations, and fertilizer dosages before any downstream use.
