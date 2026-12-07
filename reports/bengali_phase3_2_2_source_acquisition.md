# Phase 3.2.2 – Bengali Original Source Acquisition Report

**Date:** December 7, 2026  
**Project:** Offline Multilingual Agriculture Assistant (`agriculture-slm`)  
**Storage Directory:** `data/raw/agricultural_documents/bengali/original/`  
**Status:** **STOPPED BEFORE PRODUCTION INGESTION** *(Original `data_sources.csv`, production RAG code, LoRA adapter, and 25-query benchmark remain untouched.)*

---

## 1. Official Pages Inspected

| # | Official URL | Inspection Result | Bengali Documents Found |
|---:|:---|:---|:---|
| **1** | `https://matirkatha.wb.gov.in/` | **DNS Resolution Failed** (`NameResolutionError: Failed to resolve 'matirkatha.wb.gov.in'`) | None accessible |
| **2** | `https://matirkatha.wb.gov.in/weathers` | **DNS Resolution Failed** (`NameResolutionError: Failed to resolve 'matirkatha.wb.gov.in'`) | None accessible |
| **3** | `https://www.ubkv.ac.in/publication/` | **HTTP 200 (SSL Valid)** — 199 Bengali chars in HTML | `Uttarer-Krishi-Katha-2nd.pdf`, `Uttarer-Krishi-Katha-3rd.pdf` (13 MB each, 8-page scanned image-only PDFs, 0 extracted text; not retained) |
| **4** | `https://www.ubkv.ac.in/weather-forecast-agro-advisory/` | **HTTP 200 (SSL Valid)** — 1,378 Bengali chars in HTML | **4 Bengali PDFs downloaded** (see Section 2) |
| **5** | `https://www.bckv.edu.in/index.php/en/research-en/research-projects-activities-en/agromet-advisory-service-en` | **HTTP 200 (SSL Valid)** — 0 Bengali chars in HTML | None |

---

## 2. Downloaded Files & Extraction Quality (`data/raw/agricultural_documents/bengali/original/`)

Four official UBKV Bengali PDFs were downloaded and audited with `PyMuPDF` and `pypdf` (`NFC` normalized):

1. **`Aman-Dhaner-Rog-O-Paramarsha_UBKV.pdf`** (`28,562` bytes, `1` page)
   - **Title / Topic:** *আমন ধানের ছত্রাক জনিত বাদামি দাগ, ঝলসা রোগ ও খোলা ধ্ব্সা রোগ...* (Rice fungal diseases & pest advisory).
   - **Publisher:** Uttar Banga Krishi Viswavidyalaya (UBKV) — Disease and Pestilence Warning System (DPWS).
   - **Dates:** PDF `CreationDate`: `2015-10-06`; HTTP `Last-Modified`: `2019-07-21`.
   - **Extraction Quality:** **`0` Bengali Unicode chars (`U+0980–U+09FF`)**. Uses legacy non-Unicode ANSI Bengali font (`Ešlh‰ L«¢o ¢hnÄ¢hcÉ¡mu...`). **Not searchable Unicode.**

2. **`Advisory-for-Alur-Nabidhawa-_DPWS.pdf`** (`32,311` bytes, `1` page)
   - **Title / Topic:** *আলুর নাবি ধ্বসা ও অন্যান্য রোগ প্রতিরোধে আমাদের পরামর্শ* (Potato late blight & disease advisory — **does not cover potato fertilizer management**).
   - **Publisher:** UBKV — Disease and Pestilence Warning System (DPWS).
   - **Dates:** PDF `CreationDate`: `2015-02-04`; HTTP `Last-Modified`: `2019-07-21`.
   - **Extraction Quality:** **`0` Bengali Unicode chars**. Uses legacy non-Unicode ANSI Bengali font. **Not searchable Unicode.**

3. **`UBKVWeather_Bangla.pdf`** (`312,530` bytes, `2` pages)
   - **Title / Topic:** Weather Forecast & Agro-Advisory Report (Bangla), includes `6` mentions of `ধান` (rice).
   - **Publisher:** UBKV (Gramin Krishi Mausam Sewa, Pundibari, Cooch Behar) & IMD.
   - **Dates:** PDF `CreationDate` / HTTP `Last-Modified`: `2021-05-13`.
   - **Extraction Quality:** `6,606` Bengali Unicode chars, **corrupted** with ASCII control characters (`\x02`, `\x06`, `\x0b`, `\r`, `\x11`, `\x15`, `\x18`) and broken glyph mappings (`উ\x02র ব\x06 কৃিষ িব\x0bিবদ\rালয়`).

4. **`IBF_Bulletin_05.29.2025_Ben.pdf`** (`702,771` bytes, `2` pages)
   - **Title / Topic:** Special Bulletin – Bengali (weather-based agro-advisory; mentions `ধান` `10` times and `গম` `6` times).
   - **Publisher:** UBKV (Gramin Krishi Mausam Sewa, Pundibari, Cooch Behar) & IMD.
   - **Dates:** PDF `CreationDate` / HTTP `Last-Modified`: `2025-05-29`.
   - **Extraction Quality:** `2,900` Bengali Unicode chars, **corrupted** with mixed Bijoy ANSI (`Ešl h‰ L«¢o`) and shifted vowel signs (`মমৌসম মসবা মকন্দ্র`, `মকাচষবহার`, `ষবজ্ঞান`).

---

## 3. Source, Licence Verification & Missing Crop Coverage

- **Licence / Reuse Terms:** The UBKV portal footer explicitly states: **`Copyright 2024 ubkv.ac.in . All rights reserved`**. No open redistribution licence (`CC BY`, `GODL`, etc.) is stated on the pages or inside the PDFs. Redistribution permission is **not granted / `UNKNOWN`**.
- **Missing Crop Coverage:**
  - **Tomato Disease Management:** **`NOT FOUND`** across all accessible inspected portals.
  - **Wheat Cultivation & Irrigation Management:** **`NOT FOUND`** as a dedicated cultivation/irrigation guide (only brief mentions in `IBF_Bulletin_05.29.2025_Ben.pdf`).
  - **Potato Fertilizer Management:** **`NOT FOUND`** (the UBKV potato PDF covers late blight disease, not fertilizer schedules).
  - **Matir Katha (`matirkatha.wb.gov.in`):** Unreachable due to DNS resolution failure.

---

## 4. Proposed Metadata Table (For Review Only — `data_sources.csv` Not Modified)

| filename | crop | language | publisher | publication_date | source_url | download_url | licence | extraction_method | verification_status |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| `Aman-Dhaner-Rog-O-Paramarsha_UBKV.pdf` | rice | bengali | UBKV (DPWS, Pundibari) | 2015-10-06 | `https://www.ubkv.ac.in/weather-forecast-agro-advisory/` | `https://www.ubkv.ac.in/wp-content/uploads/Aman-Dhaner-Rog-O-Paramarsha_UBKV.pdf` | `UNKNOWN` *(Portal: Copyright 2024 ubkv.ac.in . All rights reserved)* | Legacy ANSI font (`0` Unicode bn chars; needs OCR `ben` + manual check) | `SOURCE_FOUND_NOT_UNICODE_READY` |
| `Advisory-for-Alur-Nabidhawa-_DPWS.pdf` | potato (disease only) | bengali | UBKV (DPWS, Pundibari) | 2015-02-04 | `https://www.ubkv.ac.in/weather-forecast-agro-advisory/` | `https://www.ubkv.ac.in/wp-content/uploads/Advisory-for-Alur-Nabidhawa-_DPWS.pdf` | `UNKNOWN` *(Portal: Copyright 2024 ubkv.ac.in . All rights reserved)* | Legacy ANSI font (`0` Unicode bn chars; needs OCR `ben` + manual check) | `SOURCE_FOUND_NOT_UNICODE_READY` |
| `UBKVWeather_Bangla.pdf` | rice / weather | bengali | UBKV (GKMS) & IMD | 2021-05-13 | `https://www.ubkv.ac.in/weather-forecast-agro-advisory/` | `https://www.ubkv.ac.in/wp-content/uploads/UBKVWeather_Bangla.pdf` | `UNKNOWN` *(Portal: Copyright 2024 ubkv.ac.in . All rights reserved)* | Corrupted PDF text (ctrl chars; needs OCR `ben`) | `SOURCE_FOUND_CORRUPTED_TEXT` |
| `IBF_Bulletin_05.29.2025_Ben.pdf` | rice, wheat / weather | bengali | UBKV (GKMS) & IMD | 2025-05-29 | `https://www.ubkv.ac.in/weather-forecast-agro-advisory/` | `https://www.ubkv.ac.in/wp-content/uploads/IBF_Bulletin_05.29.2025_Ben.pdf` | `UNKNOWN` *(Portal: Copyright 2024 ubkv.ac.in . All rights reserved)* | Corrupted PDF text (Bijoy/vowel shifts; needs OCR `ben`) | `SOURCE_FOUND_CORRUPTED_TEXT` |

---

## 5. Final Verdict per Crop

| Required Crop Topic | Final Verdict | Explanation |
|:---|:---|:---|
| **1. Rice cultivation & disease management** | **`SOURCE FOUND BUT LICENCE UNKNOWN`** *(also `NOT READY` for direct text extraction)* | Official UBKV rice disease PDF (`Aman-Dhaner-Rog-O-Paramarsha_UBKV.pdf`) downloaded, but uses non-Unicode ANSI font and UBKV footer states `All rights reserved`. |
| **2. Potato cultivation & fertilizer management** | **`SOURCE FOUND BUT LICENCE UNKNOWN`** *(partial topic: late blight only; `NOT READY`)* | Official UBKV potato late blight PDF (`Advisory-for-Alur-Nabidhawa-_DPWS.pdf`) downloaded, but lacks fertilizer schedules, uses non-Unicode ANSI font, and licence is `All rights reserved` / `UNKNOWN`. |
| **3. Tomato disease management** | **`NOT FOUND`** | No Bengali tomato disease document found on UBKV or BCKV; `matirkatha.wb.gov.in` failed DNS resolution. |
| **4. Wheat cultivation & irrigation management** | **`NOT FOUND`** | No dedicated Bengali wheat cultivation/irrigation guide found (only 6 brief mentions in `IBF_Bulletin_05.29.2025_Ben.pdf`, which has corrupted text). |
