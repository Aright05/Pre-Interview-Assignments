"""Command-line demonstration and verification of the multilingual text preprocessing pipeline.

Processes the required multilingual, Romanized, mixed-script, and edge-case examples,
displaying original and normalized queries, language and script detection,
transliteration status, and word/character statistics.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agriculture_slm.preprocessing.multilingual_pipeline import (
    MultilingualPipeline,
    process_query,
)

SAMPLE_QUERIES = [
    # 1. Hindi native
    ("Hindi Native (Devanagari)", "गेहूं के पत्ते पीले हो रहे हैं"),
    # 2. Gujarati native
    ("Gujarati Native", "ઘઉંના પાંદડા પીળા થઈ રહ્યા છે"),
    # 3. Marathi native
    ("Marathi Native (Devanagari)", "गव्हाची पाने पिवळी पडत आहेत"),
    # 4. Roman Hindi
    ("Roman Hindi", "gehu ke patte pile ho rhe h"),
    # 5. Roman Gujarati
    ("Roman Gujarati", "gujarat ma kapas na paan pila thay che"),
    # 6. Roman Marathi
    ("Roman Marathi", "majhya shetatil pik changle nahi"),
    # 7. Hindi-English mixed
    ("Hindi-English Mixed", "गेहूं crop ke patte yellow ho rahe hain"),
    # 8. Gujarati-English mixed
    ("Gujarati-English Mixed", "મારા cotton ના પાકમાં disease છે"),
    # 9. Marathi-English mixed
    ("Marathi-English Mixed", "माझ्या wheat crop ला पाणी द्यावे"),
    # 10. Empty query
    ("Empty Query", ""),
    # 11. Whitespace only
    ("Whitespace Query", "    \t  \n "),
    # 12. Unknown / Non-lexical
    ("Unknown Query", "xyzabc klmno pqrs"),
    # 13. Punctuation heavy
    ("Punctuation Heavy", "Wheat crop ????!!!!!..... yellow spots???"),
]


def main() -> int:
    """Run multilingual pipeline demonstration over all sample queries."""
    print("=" * 80)
    print("Multilingual Text Preprocessing Pipeline Demonstration")
    print("=" * 80)

    pipeline = MultilingualPipeline(attempt_transliteration=True)

    for category, text in SAMPLE_QUERIES:
        res = pipeline.process_query(text)
        print(f"\n[{category}]")
        print(f"  Original Query        : {repr(res['original_query'])}")
        print(f"  Normalized Query      : {repr(res['normalized_query'])}")
        print(f"  Detected Script       : {res['detected_script']}")
        print(f"  Detected Language     : {res['detected_language']} (conf: {res['language_confidence']})")
        print(f"  Is Mixed Language     : {res['is_mixed_language']}")
        print(f"  Transliteration Status: {res['transliteration_status']}")
        print(f"  Word / Char Count     : {res['word_count']} words, {res['char_count']} chars")

    print("\n" + "=" * 80)
    print("Demonstration completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
