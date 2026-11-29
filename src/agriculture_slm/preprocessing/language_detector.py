"""Script and language detection for Hindi, Gujarati, Marathi, English, and mixed Roman queries.

Important design principle:
    Roman-script input is NOT automatically classified as English.
    Curated agricultural and function-word lexicons are used to distinguish
    Romanized Hindi/Gujarati/Marathi and mixed-language queries from English.
"""

from __future__ import annotations

import re
from typing import Optional

import pandas as pd


DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
GUJARATI_RE = re.compile(r"[\u0A80-\u0AFF]")
LATIN_RE = re.compile(r"[A-Za-z]")
TOKEN_RE = re.compile(r"[A-Za-z]+|[\u0900-\u097F]+|[\u0A80-\u0AFF]+")

# Native-script cues for Devanagari disambiguation (Hindi vs Marathi).
MARATHI_NATIVE_CUES = {
    "आहे", "आहेत", "नाही", "नाहीत", "माहिती", "करावे", "करावी", "करावा",
    "पाहिजे", "फवारणी", "पिकाची", "पिकावर", "शेतकरी", "लागवड", "खते",
    "कीड", "रोग", "कांदा", "कापूस", "तूर", "हरभरा", "ऊस", "भात",
    "कोणती", "कसे", "कशी", "काय", "मिळेल",
}

HINDI_NATIVE_CUES = {
    "है", "हैं", "नहीं", "कैसे", "क्या", "क्यों", "कब", "करें", "करना",
    "लगाएं", "लगाये", "चाहिए", "जानकारी", "किसान", "फसल", "खाद", "दवा",
    "दवाई", "कीट", "पत्ती", "पीली", "गेहूं", "धान", "सरसों", "चना",
    "छिड़काव", "बताएं", "बताइए", "में", "की", "का", "को", "से",
}

# Romanized Indic cues (kept domain-accurate to avoid false English classification).
ROMAN_HINDI_CUES = {
    "hai", "hain", "kya", "kaise", "kab", "kyon", "kyu", "mein", "me", "ka",
    "ki", "ke", "ko", "se", "par", "ho", "raha", "rahi", "rahe", "karna",
    "karana", "kare", "karein", "karen", "lagaye", "lagayen", "lagana",
    "dalna", "dale", "daale", "chhidkav", "chhidkaw", "batao", "bataye",
    "bataiye", "fasal", "kheti", "khad", "dawa", "dawai", "beej", "pani",
    "paani", "patti", "peeli", "pili", "sukh", "sukha", "rog", "keeda",
    "kida", "keet", "gehu", "gehun", "dhan", "dhaan", "kapas", "chana",
    "sarson", "makka", "aalu", "alu", "tamatar", "mirch", "shimala", "shimla",
    "kaddu", "bhindi", "baingan", "pyaj", "pyaz", "lahsun", "adrak", "haldi",
    "moong", "urad", "arhar", "masoor", "elli", "illi", "tana", "jad",
    "jankari", "upay", "ilaj", "roktham", "jhad", "gir", "sikud", "sikur",
    "kisan", "boaring", "kharif", "rabi", "zaid", "bhij", "pila",
}

ROMAN_MARATHI_CUES = {
    "aahe", "aahet", "ahe", "ahet", "nahi", "kase", "kashi", "kay", "karave",
    "karavi", "karayche", "favarni", "fawarni", "pik", "pika", "pikavar",
    "sheti", "shetkari", "mahiti", "lagwad", "lagvad", "kanda", "kapus",
    "bhat", "tandul", "tur", "harbhara", "oos", "us", "khate", "khat",
    "kid", "kide", "ali", "pani", "paani", "bi", "biyane", "utpadan",
    "rog", "konti", "konta", "milte", "dya", "sanga",
}

ROMAN_GUJARATI_CUES = {
    "che", "chhe", "nathi", "kevi", "rite", "kevu", "karvu", "karsho",
    "kheti", "pak", "dava", "biyaran", "khatar", "pani", "paani", "magfali",
    "mungfali", "kapas", "juwar", "bajri", "ghau", "jeeru", "jiru", "variyali",
    "khedut", "iyad", "roog", "rog", "pila", "pilo", "chhantvavu", "chhantkav",
    "aave", "thay", "shing", "tuver", "adadi", "chana",
}

ENGLISH_STOP_AND_AGRI_CUES = {
    "what", "how", "which", "when", "where", "why", "is", "are", "the", "of",
    "in", "for", "to", "on", "and", "or", "with", "from", "about", "ask",
    "asking", "control", "measures", "management", "disease", "pest", "insect",
    "problem", "time", "sowing", "planting", "seed", "rate", "variety",
    "varieties", "fertilizer", "dose", "spray", "treatment", "remedy",
    "yellow", "leaf", "leaves", "wilt", "blight", "borer", "aphid", "thrips",
    "mite", "mites", "whitefly", "rust", "rot", "drop", "flower", "fruit",
    "crop", "soil", "irrigation", "water", "weather", "scheme", "subsidy",
    "information", "details", "training", "contact", "wheat", "rice", "paddy",
    "cotton", "tomato", "potato", "mustard", "brinjal", "chilli", "chillies",
    "onion", "soybean", "maize", "sugarcane", "groundnut", "gram",
}

MARATHI_STATES = {"MAHARASHTRA", "GOA"}
GUJARATI_STATES = {"GUJARAT", "DAMAN AND DIU", "DADRA AND NAGAR HAVELI"}
HINDI_STATES = {
    "UTTAR PRADESH", "MADHYA PRADESH", "BIHAR", "RAJASTHAN", "HARYANA",
    "HIMACHAL PRADESH", "UTTARAKHAND", "JHARKHAND", "CHHATTISGARH", "DELHI",
}


def detect_script_type(text: str) -> str:
    """Detect whether text uses native Devanagari/Gujarati, Roman, mixed, or unknown script."""
    if not text or not text.strip():
        return "unknown"

    has_deva = bool(DEVANAGARI_RE.search(text))
    has_guj = bool(GUJARATI_RE.search(text))
    has_lat = bool(LATIN_RE.search(text))

    native_count = int(has_deva) + int(has_guj)
    if native_count > 0 and has_lat:
        return "mixed"
    if has_deva and not has_guj:
        return "native"
    if has_guj and not has_deva:
        return "native"
    if native_count > 1:
        return "mixed"
    if has_lat:
        return "roman"
    return "unknown"


def _score_roman_tokens(
    tokens: list[str],
    state_hint: Optional[str] = None,
) -> tuple[str, str]:
    """Classify Roman-script text into english, hindi, gujarati, marathi, mixed, or unknown."""
    if not tokens:
        return "unknown", "unknown"

    token_set = [t.lower() for t in tokens]
    hi_hits = sum(1 for t in token_set if t in ROMAN_HINDI_CUES)
    mr_hits = sum(1 for t in token_set if t in ROMAN_MARATHI_CUES)
    gu_hits = sum(1 for t in token_set if t in ROMAN_GUJARATI_CUES)
    en_hits = sum(1 for t in token_set if t in ENGLISH_STOP_AND_AGRI_CUES)

    state_norm = (state_hint or "").strip().upper()
    if state_norm in MARATHI_STATES and mr_hits > 0:
        mr_hits += 1
    elif state_norm in GUJARATI_STATES and gu_hits > 0:
        gu_hits += 1
    elif state_norm in HINDI_STATES and hi_hits > 0:
        hi_hits += 1

    indic_scores = {"hindi": hi_hits, "marathi": mr_hits, "gujarati": gu_hits}
    best_indic_lang = max(indic_scores, key=indic_scores.get)
    best_indic_score = indic_scores[best_indic_lang]

    # Disambiguate shared Roman words when both Hindi and regional cues exist.
    if best_indic_score > 0 and en_hits > 0:
        return "mixed", "roman"
    if best_indic_score > 0:
        # Require at least one clear cue; if multiple Indic languages tie, mark mixed.
        tied = [lang for lang, sc in indic_scores.items() if sc == best_indic_score and sc > 0]
        if len(tied) > 1:
            return "mixed", "roman"
        return best_indic_lang, "roman"
    if en_hits >= 1:
        return "english", "roman"
    return "unknown", "roman"


def detect_language_and_script(
    text: str,
    state_hint: Optional[str] = None,
) -> tuple[str, str]:
    """Detect (language, script_type) for native, Roman, and mixed-language queries.

    Returns:
        language: one of {'hindi', 'gujarati', 'marathi', 'english', 'mixed', 'unknown'}
        script_type: one of {'native', 'roman', 'mixed', 'unknown'}
    """
    if not text or not text.strip():
        return "unknown", "unknown"

    script_type = detect_script_type(text)
    if script_type == "unknown":
        return "unknown", "unknown"

    tokens = TOKEN_RE.findall(text)
    has_deva = bool(DEVANAGARI_RE.search(text))
    has_guj = bool(GUJARATI_RE.search(text))
    has_lat = bool(LATIN_RE.search(text))

    if has_guj and not has_deva and not has_lat:
        return "gujarati", "native"

    if has_deva and not has_guj and not has_lat:
        mr_score = sum(1 for t in tokens if t in MARATHI_NATIVE_CUES)
        hi_score = sum(1 for t in tokens if t in HINDI_NATIVE_CUES)
        state_norm = (state_hint or "").strip().upper()
        if state_norm in MARATHI_STATES:
            mr_score += 1
        elif state_norm in HINDI_STATES:
            hi_score += 1
        if mr_score > hi_score:
            return "marathi", "native"
        if hi_score > 0 or mr_score == 0:
            return "hindi", "native"
        return "unknown", "native"

    if (has_deva or has_guj) and has_lat:
        return "mixed", "mixed"

    # Pure Roman script: never assume English automatically.
    return _score_roman_tokens(tokens, state_hint=state_hint)


def annotate_language_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Populate 'language' and 'script_type' columns on a standardized DataFrame."""
    out = df.copy()
    has_state = "source_state" in out.columns
    languages: list[str] = []
    scripts: list[str] = []

    queries = out["cleaned_query"].fillna("").astype(str).tolist()
    states = out["source_state"].fillna("").astype(str).tolist() if has_state else [""] * len(queries)

    for query, state in zip(queries, states):
        lang, script = detect_language_and_script(query, state_hint=state)
        languages.append(lang)
        scripts.append(script)

    out["language"] = languages
    out["script_type"] = scripts
    return out
