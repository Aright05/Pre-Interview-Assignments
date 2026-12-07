# Phase 3.2.1 – Bengali Agricultural PDF Extraction Audit

**Date:** December 7, 2026  
**Project:** Offline Multilingual Agriculture Assistant (`agriculture-slm`)  
**Audit Directory:** `data/raw/agricultural_documents/bengali/`  
**Scope:** Read-only extraction, Unicode, OCR feasibility, and source/licence audit of 4 Bengali agricultural PDFs.  
**Overall Verdict:** **`NEEDS ORIGINAL SOURCE` / `NEEDS OCR`** *(Embedded text is corrupted in all 4 PDFs; Bengali Tesseract `ben` model is not installed; original institutional URLs/dates/licences cannot be independently verified.)*

---

## 1. Four-Document Audit Table

| # | Filename | Pages | Size | PDF Producer | Topic (Verified from Rendered Pages) | pypdf / PyMuPDF Status | Bengali Unicode Quality | Source Verification & Licence | Verdict |
|---:|:---|---:|---:|:---|:---|:---|:---|:---|:---|
| **1** | `Potato_Cultivation_and_Fertilizer_Management_Bengali.pdf` | 1 | 31.4 KB | `WeasyPrint 62.3` | Potato cultivation, varieties, seed treatment, NPK/Zn/B fertilizer table, irrigation & late blight | **CORRUPTED** (`pypdf`: 1,335 `bn` chars; `PyMuPDF`: 1,334 `bn` chars, 19 ctrl chars) | Dropped pre-base vowels, broken conjuncts, stray ASCII (`7`, `=`, `%`, `\x1b`, `ǭ`, `ǂ`) | Claims Matir Katha & UBKV; no URL/date; **Not independently verified**; Licence: **`UNKNOWN`** | **`NEEDS ORIGINAL SOURCE` / `NEEDS OCR`** |
| **2** | `Rice_Cultivation_and_Disease_Management_Bengali.pdf` | 2 | 35.3 KB | `WeasyPrint 62.3` | Rice varieties (Kharif/Boro), seed rate/treatment, NPK/Zn/B table, 4-disease management table | **CORRUPTED** (`pypdf`: 1,598 `bn` chars; `PyMuPDF`: 1,598 `bn` chars) | Dropped pre-base vowels, broken conjuncts, stray ASCII (`7`, `=`, `%`, `"`, `ǭ`, `ǂ`) | Claims Matir Katha & UBKV; no URL/date; **Not independently verified**; Licence: **`UNKNOWN`** | **`NEEDS ORIGINAL SOURCE` / `NEEDS OCR`** |
| **3** | `Tomato_Disease_Management_Bengali.pdf` | 1 | 33.9 KB | `WeasyPrint 62.3` | Tomato nursery solarization/seed treatment, 5-disease table (incl. Thiamethoxam 25% WG) | **CORRUPTED** (`pypdf`: 1,503 `bn` chars; `PyMuPDF`: 1,503 `bn` chars) | Vowel sign `া`/`ো` confusion, broken conjuncts, stray ASCII (`7`, `=`, `%`, `ǭ`, `ǂ`) | Claims Matir Katha & UBKV; no URL/date; **Not independently verified**; Licence: **`UNKNOWN`** | **`NEEDS ORIGINAL SOURCE` / `NEEDS OCR`** |
| **4** | `Wheat_Irrigation_and_Cultivation_Bengali.pdf` | 1 | 30.4 KB | `WeasyPrint 62.3` | Wheat sowing dates, seed rate/treatment, NPK + boron, 5 critical irrigation stages table | **CORRUPTED** (`pypdf`: 1,338 `bn` chars; `PyMuPDF`: 1,337 `bn` chars, 1 ctrl char) | Dropped pre-base vowels, broken conjuncts, stray ASCII (`7`, `=`, `%`, `ǭ`, `ǂ`) | Claims Matir Katha & UBKV; no URL/date; **Not independently verified**; Licence: **`UNKNOWN`** | **`NEEDS ORIGINAL SOURCE` / `NEEDS OCR`** |

**Missing Documents:** None of the four expected topic PDFs are missing (`4/4` files present).

---

## 2. Extraction Quality & Bengali Unicode Analysis

Both `pypdf` and `PyMuPDF` (`pymupdf`) were tested on all 4 PDFs, followed by Unicode `NFC` normalization on temporary in-memory copies (originals untouched).

- **Visual Rendering (150 DPI PNG inspection):** All 5 pages across the 4 PDFs render cleanly visually with legible Bengali headings, bullet points, and structured tables using embedded `Noto-Sans-Bengali`, `Noto-Sans-Bengali-Bold`, `DejaVu-Sans`, `DejaVu-Sans-Bold`, and `Noto-Serif`.
- **Embedded Text Layer Failure:** `WeasyPrint 62.3` emitted glyph-reordered `ToUnicode` CMap mappings for Bengali shaping. Although standard replacement (`\ufffd`) and Private Use Area (`U+E000–U+F8FF`) counts are `0`, **lexical Bengali words are systematically corrupted**:
  - **`pypdf`:** Drops pre-base vowel signs (`ি` `U+09BF`, `ে` `U+09C7`), splits conjuncts with spaces, and in `Tomato_Disease_Management_Bengali.pdf` substitutes `া` with `ো`.
  - **`PyMuPDF`:** Emits stray ASCII/control/Latin-extended characters (`7`, `=`, `%`, `"`, `\x1b`, `ǭ`, `ǂ`) in place of Bengali vowel glyphs/ligatures (`ctrl=19` in Potato, `ctrl=1` in Wheat).

### Corrupted Text Examples (Actual Extracted Output vs. Rendered Page)

| Document | Rendered Page Text (Visual) | `pypdf` Extracted Output | `PyMuPDF` Extracted Output |
|:---|:---|:---|:---|
| **Potato** | `আলু চাষ ও সার ব্যবস্থাপনা নির্দেশিকা` | `আলু চাষ ও সার ব্যবস্থাপনা নর্দে শিকা` | `আলু চাষ ও সার ব্যবস্থাপনা 7ন=%র্দে7শিকা` |
| **Potato** | `উত্তরবঙ্গ কৃষি বিশ্ববিদ্যালয় (UBKV)` | `উত্তরবঙ্গ কৃ ষি বশ্ববদ্যালয় (UBKV)` | `উত্তরবঙ্গ কৃ7ষি 7বশ্ব7বদ্যালয় (UBKV)` |
| **Potato** | `কুফরি জ্যোতি, কুফরি চন্দ্রমুখী` | `কু ফর ্যাতি, কু ফর চন্দ্রমুখী` | `কুফ7র ǂ\x1b্যা7তি, কুফ7র চন্দ্রমুখী` |
| **Rice** | `ধান চাষ ও রোগ ব্যবস্থাপনা নির্দেশিকা` | `ধান চাষ ও রাগ ব্যবস্থাপনা নর্দে শিকা` | `ধান চাষ ও ǂরাগ ব্যবস্থাপনা 7ন=%র্দে7শিকা` |
| **Tomato** | `টমেটো রোগ ব্যবস্থাপনা নির্দেশিকা` | `টমেটো রোগ ব্যবস্থোপনো নর্দে শিকো` | `ট=মে=টো ǂরোগ ব্যবস্থোপনো 7ন=%র্দে7শিকো` |
| **Wheat** | `সময়মতো বপন (১৫–৩০ নভেম্বর)` | `সেময়মতা বপন (১৫–৩০ নভেম্বর)` | `সেময়ম=তা বপন (১৫–৩০ ন=ভেম্বর)` |

**Safety Note:** All 4 PDFs contain numerical fertilizer doses, seed rates, and chemical formulations/rates (e.g., `ম্যানকোজেব ৭৫% WP @ ২.৫ গ্রাম/লিটার`, `ট্রাইসাইক্লাজল ৭৫% WP @ ০.৬ গ্রাম/লিটার`, and `থায়ামেথক্সাম ২৫% WG @ ০.৩ গ্রাম/লিটার` in Tomato). Ingesting corrupted text would break BM25 keyword matching and risk corrupting chemical names or dosages.

---

## 3. OCR Feasibility Findings

- **Installed Binary:** `C:\Program Files\Tesseract-OCR\tesseract.EXE` is installed.
- **Installed Language Models (`tesseract --list-langs`):** Only `eng` and `osd` are installed.
- **Bengali OCR Status:** **UNAVAILABLE** — the Bengali trained data file (`ben.traineddata`) is missing from `C:\Program Files\Tesseract-OCR\tessdata\`.
- **Exact Dependency Required:** Install `ben.traineddata` (Tesseract Bengali language model, e.g., from `tesseract-ocr/tessdata_best` or `tessdata_fast`) into `C:\Program Files\Tesseract-OCR\tessdata\` before running Bengali OCR (`tesseract <page.png> stdout -l ben+eng --psm 6`).
- **OCR Verification Requirement:** Even after installing `ben.traineddata`, OCR output on tables, fertilizer quantities, chemical names, concentrations, and application rates must be manually verified against the rendered page images before any ingestion.

---

## 4. Source Metadata & Licensing Audit

| Field | Finding Across All 4 PDFs |
|:---|:---|
| **Claimed Publisher (in text)** | West Bengal Department of Agriculture (Matir Katha) and Uttar Banga Krishi Viswavidyalaya (UBKV) |
| **PDF Metadata (`title`, `author`, `creationDate`, `modDate`)** | All empty (`''`); only `producer: WeasyPrint 62.3` is populated |
| **Publication Date** | Not present in text or PDF metadata |
| **Original Source URL** | Not present in text, PDF metadata, or `data/metadata/data_sources.csv` |
| **Licence Status** | **`UNKNOWN`** |
| **Independent Verification** | **NOT VERIFIED** — naming an institution inside a WeasyPrint-generated PDF does not verify official institutional publication |

---

## 5. Recommended Extraction Method & Final Verdict

1. **Primary Recommendation (`NEEDS ORIGINAL SOURCE`):** Obtain the original, verifiable Bengali Unicode source files (HTML/TXT/UTF-8 PDFs) directly from the official institutional portals (`https://matirkatha.wb.gov.in` and `https://www.ubkv.ac.in/?page_id=314`), and record exact URLs, download dates, and `UNKNOWN` (or verified) licences in `data/metadata/data_sources.csv`.
2. **Secondary Fallback (`NEEDS OCR`):** If these 4 local PDFs must be extracted, **do not** use `pypdf` or `PyMuPDF` text extraction. Instead:
   - Install `ben.traineddata` into `C:\Program Files\Tesseract-OCR\tessdata\`.
   - Render each page at 300 DPI and run `tesseract -l ben+eng`, followed by strict human verification of all chemical names, percentages, and dosage numbers against the rendered images.
   - Note that `Tomato_Disease_Management_Bengali.pdf` references `থায়ামেথক্সাম` (Thiamethoxam), which is subject to `SafetyGuard` precautionary dosage withholding.

**Final Phase 3.2.1 Verdict:** **`NEEDS ORIGINAL SOURCE` / `NEEDS OCR`** — **NOT READY** for production RAG ingestion.
