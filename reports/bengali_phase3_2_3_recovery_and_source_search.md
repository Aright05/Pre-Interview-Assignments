# Phase 3.2.3 – Bengali Legacy Encoding Recovery & Missing Source Investigation

**Date:** December 7, 2026  
**Project:** Offline Multilingual Agriculture Assistant (`agriculture-slm`)  
**Status:** **AUDIT COMPLETE — NO PRODUCTION INGESTION PERFORMED** *(Original PDFs, `data_sources.csv`, RAG code, LoRA adapter, training datasets, and 25-query benchmark remain untouched.)*

---

## Part A – Legacy Encoding Recovery Audit

### 1. Embedded Font & ToUnicode CMap Identification

Inspected both UBKV PDFs in `data/raw/agricultural_documents/bengali/original/` using `pypdf` and `PyMuPDF`:

| File | Primary Bengali Font | Subtype & Encoding | `/ToUnicode` CMap | Overprinting / Artifacts |
|:---|:---|:---|:---|:---|
| `Aman-Dhaner-Rog-O-Paramarsha_UBKV.pdf` | `/HBSAIL+AmarBanglaNormal` *(also `/Times-Bold`, `/Symbol`, `/Times-Roman`)* | `/TrueType`, `/Encoding=None` | `True` (1-byte `<00>-<ff>` mapped to Latin/ASCII glyphs, e.g. `<01>->0045`, `<02>->0161`) | Bold headings overprinted **4×** (`\n` repeated 4 times) |
| `Advisory-for-Alur-Nabidhawa-_DPWS.pdf` | `/HBSAIL+AmarBanglaNormal` *(also `/Times-Bold`, `/KPSHBO+Wingdings`, `/Helvetica`, `/Times-Roman`)* | `/TrueType`, `/Encoding=None` | `True` (1-byte `<00>-<ff>` mapped to Latin/ASCII glyphs) | Bold headings overprinted **4×** (`\n` repeated 4 times) |

- **Encoding Family:** **`AmarBangla`** (`AmarBanglaNormal`), a legacy **non-Unicode ANSI/ASCII-mapped Bengali font** (similar in architecture to Bijoy/SutonnyMJ, but with its own Amar Bangla character-to-glyph table).
- **Reliable Automated Mapping:** No built-in or verified deterministic `AmarBangla -> Unicode` converter is installed in `.venv`. Standard Bijoy-to-Unicode tables do **not** reliably match `AmarBangla` without font-specific glyph mapping and ligature/pre-base vowel reordering, and 4× faux-bold overprinting duplicates heading lines.

### 2. Comparison Examples (Extracted Legacy Text vs. Rendered Original Pages)

| Document | Extracted Legacy Text (`PyMuPDF`) | Rendered Page Text (Visual) |
|:---|:---|:---|
| **Rice (`Aman-Dhaner...`)** | `Ešlh‰ L«¢o ¢hnÄ¢hcÉ¡mu` *(×4)* | `উত্তরবঙ্গ কৃষি বিশ্ববিদ্যালয়` |
| **Rice (`Aman-Dhaner...`)** | `−l¡N J −f¡L¡l paLÑ£Lle fËLÒf` *(×4)* | `রোগ ও পোকার সতর্কীকরন প্রকল্প` |
| **Rice (`Aman-Dhaner...`)** | `Bje d¡−el Rœ¡L S¢ea h¡c¡¢j c¡N, Tmp¡ −l¡N J −M¡m¡ dÆp¡ −l¡N` | `আমন ধানের ছত্রাক জনিত বাদামি দাগ, ঝলসা রোগ ও খোলা ধ্ব্সা রোগ` |
| **Potato (`Advisory-for-Alur...`)** | `Bm¤l e¡¢h dÆp¡ J AeÉ¡eÉ −l¡N fË¢a−l¡−d Bj¡−cl fl¡jnÑ` | `আলুর নাবি ধ্বসা ও অন্যান্য রোগ প্রতিরোধে আমাদের পরামর্শ` |

**Safety & Privacy Observations from Rendered Pages:**
- Both documents contain dense **chemical names, concentrations, and dosage rates** (e.g., Rice: *Validamycin / Propiconazole 1.5 ml/L*, *Trifloxystrobin + Tebuconazole 8–10 g / 15 L*, *Tricyclazole 25 g / 15 L*, *Streptomycin 1 g / 10 L*, *Copper Hydroxide 2.5 g/L*, *Alpha-cyhalothrin 10 ml / 15 L*; Potato: *Copper Oxychloride 4 g/L*, *Copper Hydroxide 2 g/L*, *Cymoxanil 8% + Mancozeb 64% at 2.0–2.5 g/L*, *Dimethomorph 1 g/L*).
- Both documents also list **personal mobile numbers of UBKV scientists** at the bottom, which must be excluded/redacted before any future indexing.

### 3. OCR Availability & Recovery Feasibility Verdict
- **Tesseract Status:** `C:\Program Files\Tesseract-OCR\tesseract.EXE` is installed, with `tessdata` containing **only `eng.traineddata` and `osd.traineddata`**.
- **Bengali OCR (`ben.traineddata`):** **NOT INSTALLED.**
- **How to Install Later (Manual Step Only):** Download `ben.traineddata` from the official `tesseract-ocr/tessdata_best` (or `tessdata_fast`) repository and place it in `C:\Program Files\Tesseract-OCR\tessdata\`, then verify with `tesseract --list-langs`.
- **Recovery Feasibility Verdict:** **`FEASIBLE WITH MANUAL REVIEW`**
  - Both PDFs render crisply at 150–300 DPI. Once `ben.traineddata` is installed (or a verified `AmarBangla` converter is applied), text recovery is feasible **only with mandatory human line-by-line verification** of all chemical names, percentages, and dosage numbers against the rendered page images, plus stripping scientist phone numbers.

---

## Part B – Missing Bengali Source Investigation (Tomato & Wheat)

Searched UBKV (`ubkv.ac.in`), BCKV (`bckv.edu.in`), West Bengal Agriculture Department (`matirkatha.wb.gov.in`), and ICAR/KVK portals (`icar.org.in`, `kvk.icar.gov.in`):

### 1. Tomato Cultivation and Disease Management in Bengali

| Candidate | Publisher | Pub. Date | Original Webpage | Download URL | Language | Extraction Quality | Licence / Reuse Status |
|:---|:---|:---|:---|:---|:---|:---|:---|
| **Vikaspedia Bengali Tomato Cultivation** *(search snippet reference)* | Vikaspedia (C-DAC / Govt. of India) | Not verified | `https://vikaspedia.in` *(redirect via search)* | HTML page (not a standalone PDF) | `bn` | HTML Unicode (not downloaded/verified locally) | **`UNKNOWN`** |
| **UBKV / BCKV / ICAR-KVK Bengali Tomato PDFs** | UBKV / BCKV / ICAR-KVK | — | `https://www.ubkv.ac.in/publication/`, `https://www.bckv.edu.in/...` | **None found** | — | — | — |
| **Matir Katha Bilingual Tomato POP** | Dept. of Agriculture, Govt. of West Bengal | — | `https://matirkatha.wb.gov.in/` | **Unreachable** (DNS resolution failed) | — | — | **`UNKNOWN`** |

**Tomato Finding:** **No verified downloadable Bengali tomato disease PDF or accessible institutional HTML document was found** on UBKV, BCKV, or ICAR/KVK portals. *(English-only `icar_ciari_pop_vegetable_cultivation.pdf` is already in the repo and cannot be counted as Bengali source coverage.)*

### 2. Wheat Cultivation and Irrigation Management in Bengali

| Candidate | Publisher | Pub. Date | Original Webpage | Download URL | Language | Extraction Quality | Licence / Reuse Status |
|:---|:---|:---|:---|:---|:---|:---|:---|
| **`IBF_Bulletin_05.29.2025_Ben.pdf`** *(incidental mention only)* | UBKV (GKMS) & IMD | 2025-05-29 | `https://www.ubkv.ac.in/weather-forecast-agro-advisory/` | `https://www.ubkv.ac.in/wp-content/uploads/IBF_Bulletin_05.29.2025_Ben.pdf` | `bn` | **Corrupted** (mixed Bijoy ANSI + shifted vowels; only 6 incidental `গম` mentions) | **`UNKNOWN`** *(Portal: Copyright 2024 ubkv.ac.in . All rights reserved)* |
| **UBKV / BCKV / ICAR-KVK Dedicated Bengali Wheat PDFs** | UBKV / BCKV / ICAR-KVK | — | `https://www.ubkv.ac.in/publication/`, `https://www.bckv.edu.in/...` | **None found** | — | — | — |
| **Matir Katha Bilingual Wheat POP** | Dept. of Agriculture, Govt. of West Bengal | — | `https://matirkatha.wb.gov.in/` | **Unreachable** (DNS resolution failed) | — | — | **`UNKNOWN`** |

**Wheat Finding:** **No dedicated Bengali wheat cultivation and irrigation guide was found** on UBKV, BCKV, or ICAR/KVK portals (`IBF_Bulletin_05.29.2025_Ben.pdf` is a short-range weather bulletin with only incidental `গম` mentions and corrupted text).

---

## Part C – Licence Status & Recommended Next Action

- **Licence Status:** UBKV portals explicitly state `Copyright 2024 ubkv.ac.in . All rights reserved` with no open redistribution licence (`CC BY` / `GODL`). All local and candidate Bengali documents must retain `licence: UNKNOWN` and remain excluded from Git (`data/raw/`).
- **Recommended Next Action:**
  1. **For Rice & Potato (UBKV `AmarBangla` PDFs):** Do **not** ingest `pypdf`/`PyMuPDF` output. Install `ben.traineddata` into `C:\Program Files\Tesseract-OCR\tessdata\`, run 300 DPI OCR (`-l ben+eng`), manually verify every chemical name and dosage against the rendered images, and strip scientist phone numbers before considering any local-only ingestion.
  2. **For Tomato & Wheat:** Retry `https://matirkatha.wb.gov.in/` from a network where WB state DNS resolves (or obtain official printed/digital Bengali POPs directly from a West Bengal KVK / BCKV / UBKV extension office). Until verified Bengali tomato and wheat sources are acquired, keep Bengali queries on those topics routing through the existing `INSUFFICIENT_EVIDENCE_EXPLANATIONS` / cross-lingual policy rather than fabricating or translating documents.
