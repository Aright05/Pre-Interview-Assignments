"""Multilingual and multi-script language identification module.

Supports Hindi, Gujarati, Marathi, English, Mixed, and Unknown.
Disambiguates Devanagari into Hindi vs Marathi using lexical markers and morphological suffixes.
Identifies Roman Hindi, Roman Gujarati, Roman Marathi, and Roman English without defaulting
Latin script to English.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Dict, List, Optional, Tuple

from agriculture_slm.preprocessing.script_detector import ScriptInfo, detect_script

# Regex tokenization for words
WORD_RE = re.compile(r"[A-Za-z]+|[\u0900-\u097F]+|[\u0980-\u09FF]+|[\u0A80-\u0AFF]+")


# Devanagari Lexical & Morphological Cues for Marathi
# Specific auxiliary verbs, oblique forms, postpositions, and distinctive vocabulary
MARATHI_NATIVE_CUES = {
    # Verb forms / auxiliaries
    "आहे", "आहेत", "नाही", "नाहीत", "होते", "होती", "होता", "करावे", "करावी", "करावा",
    "पाहिजे", "द्यावे", "द्यावी", "द्यावा", "मिळेल", "पडत", "दिसतोय", "दिसते", "येत",
    # Postpositions and case markers
    "ला", "ना", "हून", "वरून", "साठी", "मध्ये", "कडे", "पासून", "ने", "शी", "च्या", "चे", "ची",
    # Common agricultural & interrogative vocabulary
    "माहिती", "फवारणी", "पिकाची", "पिकावर", "पिकाला", "पिक", "पिके", "शेतकरी", "लागवड", "खते",
    "कीड", "रोग", "कांदा", "कापूस", "तूर", "हरभरा", "ऊस", "भात", "पाने", "गव्हाची",
    "पिवळी", "झाली", "पाणी", "किती", "कशी", "कसे", "काय", "माझ्या", "आमच्या", "शेत",
}

# Devanagari Lexical & Morphological Cues for Hindi
HINDI_NATIVE_CUES = {
    # Verb forms / auxiliaries
    "है", "हैं", "नहीं", "था", "थी", "थे", "हो", "रहा", "रही", "रहे", "हुआ", "हुई", "हुए",
    "करें", "करना", "करूं", "कीजिए", "बताएं", "बताइए", "चाहिए", "लगाएं", "लगाये",
    # Postpositions
    "में", "की", "का", "के", "को", "से", "पर", "लिए", "तक",
    # Common agricultural & interrogative vocabulary
    "कैसे", "क्या", "क्यों", "कब", "कितना", "कितनी", "जानकारी", "किसान", "फसल",
    "खाद", "दवा", "दवाई", "कीट", "पत्ती", "पत्ते", "पीली", "पीले", "गेहूं", "धान",
    "सरसों", "चना", "छिड़काव", "रोग", "उपाय", "रोकथाम", "पेड़", "पौधे", "बीज",
}

# Romanized Cues
ROMAN_HINDI_CUES = {
    "hai", "hain", "kya", "kaise", "kab", "kyon", "kyu", "mein", "me", "ka",
    "ki", "ke", "ko", "se", "par", "ho", "raha", "rahi", "rahe", "rhe", "rhi",
    "karna", "karana", "kare", "karein", "karen", "kru", "karu", "lagaye", "lagayen",
    "dalna", "dale", "daale", "chhidkav", "chhidkaw", "batao", "bataye",
    "bataiye", "fasal", "kheti", "khad", "dawa", "dawai", "beej", "pani",
    "paani", "patti", "patte", "peeli", "pili", "pile", "peele", "sukh", "sukha",
    "rog", "keeda", "kida", "keet", "gehu", "gehun", "dhan", "dhaan", "kapas",
    "chana", "sarson", "makka", "aalu", "alu", "tamatar", "mirch", "kaddu",
    "bhindi", "baingan", "pyaj", "pyaz", "lahsun", "adrak", "haldi", "moong",
    "urad", "arhar", "masoor", "elli", "illi", "tana", "jad", "jankari", "upay",
    "ilaj", "roktham", "jhad", "gir", "sikud", "sikur", "kisan", "boaring", "h",
}

ROMAN_GUJARATI_CUES = {
    "che", "chhe", "nathi", "kevi", "rite", "kevu", "karvu", "karsho",
    "kheti", "pak", "dava", "biyaran", "khatar", "pani", "paani", "magfali",
    "mungfali", "kapas", "juwar", "bajri", "ghau", "jeeru", "jiru", "variyali",
    "khedut", "iyad", "roog", "rog", "pila", "pilo", "chhantvavu", "chhantkav",
    "aave", "thay", "shing", "tuver", "adadi", "chana", "gujarat", "ma", "na",
    "paan", "pan", "kem", "chhe", "karvano", "nathi",
}

ROMAN_MARATHI_CUES = {
    "aahe", "aahet", "ahe", "ahet", "nahi", "kase", "kashi", "kay", "karave",
    "karavi", "karayche", "favarni", "fawarni", "pik", "pika", "pikanvar", "pikavar",
    "sheti", "shetkari", "mahiti", "lagwad", "lagvad", "kanda", "kapus",
    "bhat", "tandul", "tur", "harbhara", "oos", "us", "khate", "khat",
    "kid", "kide", "ali", "pani", "paani", "bi", "biyane", "utpadan",
    "rog", "konti", "konta", "milte", "dya", "sanga", "majhya", "amchya",
    "shetatil", "distoy", "diste", "padat", "changle",
}

ENGLISH_TECHNICAL_AND_STOPWORDS = {
    "what", "how", "which", "when", "where", "why", "is", "are", "the", "of",
    "in", "for", "to", "on", "and", "or", "with", "from", "about", "ask",
    "control", "measures", "management", "disease", "pest", "insect", "yellow",
    "problem", "time", "sowing", "planting", "seed", "rate", "variety",
    "varieties", "fertilizer", "dose", "spray", "treatment", "remedy",
    "leaf", "leaves", "wilt", "blight", "borer", "aphid", "thrips", "mite",
    "whitefly", "rust", "rot", "drop", "flower", "fruit", "crop", "soil",
    "water", "details", "wheat", "rice", "paddy", "cotton", "tomato", "potato",
    "mustard", "onion", "soybean", "maize",
}


@dataclass
class LanguageDetectionResult:
    """Standard output for detect_language."""

    language: str
    confidence: float
    detection_method: str
    is_mixed: bool


def _detect_devanagari_language(text: str, tokens: List[str]) -> Tuple[str, float, str]:
    """Disambiguate Hindi vs Marathi within native Devanagari text."""
    mr_hits = sum(1 for t in tokens if t in MARATHI_NATIVE_CUES)
    hi_hits = sum(1 for t in tokens if t in HINDI_NATIVE_CUES)

    # Check characteristic suffix morphological patterns
    for t in tokens:
        # Typical Marathi suffixes: -ची, -चे, -च्या, -ला, -वर, -त, -तात, -तोय
        if any(t.endswith(sfx) for sfx in ("ची", "चे", "च्या", "ला", "वर", "तील", "तोय", "तात")):
            mr_hits += 0.5
        # Typical Hindi suffixes: -ने, -यों, -ती, -ते, -ता
        if any(t.endswith(sfx) for sfx in ("यों", "ता", "ती", "ते")):
            hi_hits += 0.3

    total_hits = mr_hits + hi_hits
    if total_hits == 0:
        # Unable to confidently distinguish Hindi vs Marathi
        return "unknown", 0.30, "devanagari_unclassified"

    if mr_hits > hi_hits:
        conf = min(0.98, round(0.60 + (mr_hits / (total_hits + 1)) * 0.38, 2))
        return "marathi", conf, "devanagari_lexical_morphological"
    elif hi_hits > mr_hits:
        conf = min(0.98, round(0.60 + (hi_hits / (total_hits + 1)) * 0.38, 2))
        return "hindi", conf, "devanagari_lexical_morphological"
    else:
        # Equal hits
        return "mixed", 0.50, "devanagari_ambiguous"


def _detect_roman_language(tokens: List[str]) -> Tuple[str, float, str, bool]:
    """Classify Roman-script tokens into Hindi, Gujarati, Marathi, English, Mixed, or Unknown."""
    lower_tokens = [t.lower() for t in tokens if t.isalpha()]
    if not lower_tokens:
        return "unknown", 0.0, "roman_empty", False

    hi_hits = sum(1 for t in lower_tokens if t in ROMAN_HINDI_CUES)
    gu_hits = sum(1 for t in lower_tokens if t in ROMAN_GUJARATI_CUES)
    mr_hits = sum(1 for t in lower_tokens if t in ROMAN_MARATHI_CUES)
    en_hits = sum(1 for t in lower_tokens if t in ENGLISH_TECHNICAL_AND_STOPWORDS)

    indic_scores = {"hindi": hi_hits, "gujarati": gu_hits, "marathi": mr_hits}
    best_indic, best_indic_score = max(indic_scores.items(), key=lambda item: item[1])

    # Case A: Code-mixed (Indic + English)
    if best_indic_score > 0 and en_hits > 0:
        conf = round(min(0.95, 0.50 + 0.1 * (best_indic_score + en_hits)), 2)
        return "mixed", conf, f"roman_codemixed_{best_indic}_english", True

    # Case B: Strongly Indic Roman
    if best_indic_score > 0:
        # Check if tied between Indic languages
        ties = [lang for lang, score in indic_scores.items() if score == best_indic_score]
        if len(ties) > 1:
            return "mixed", 0.50, f"roman_indic_tie_{'_'.join(ties)}", True
        ratio = best_indic_score / len(lower_tokens)
        conf = round(min(0.95, 0.55 + 0.40 * ratio), 2)
        return best_indic, conf, f"roman_indic_lexicon_{best_indic}", False

    # Case C: English
    if en_hits > 0:
        ratio = en_hits / len(lower_tokens)
        conf = round(min(0.95, 0.55 + 0.40 * ratio), 2)
        return "english", conf, "roman_english_lexicon", False

    # Low-confidence unknown
    return "unknown", 0.20, "roman_no_lexicon_match", False


def detect_language(
    text: str,
    script_info: Optional[ScriptInfo] = None,
) -> LanguageDetectionResult:
    """Detect language for Hindi, Gujarati, Marathi, English, Mixed, and Unknown.

    Args:
        text: Input string.
        script_info: Optional precomputed ScriptInfo.

    Returns:
        LanguageDetectionResult with language, confidence, method, and is_mixed flag.
    """
    if not text or not text.strip():
        return LanguageDetectionResult(
            language="unknown",
            confidence=0.0,
            detection_method="empty_input",
            is_mixed=False,
        )

    if script_info is None:
        script_info = detect_script(text)

    tokens = WORD_RE.findall(text)
    if not tokens:
        return LanguageDetectionResult(
            language="unknown",
            confidence=0.0,
            detection_method="no_lexical_tokens",
            is_mixed=False,
        )

    # 1. Multi-script mixed query (e.g., Devanagari + Latin, Gujarati + Latin, Bengali + Latin)
    if len(script_info.detected_scripts) > 1 or script_info.primary_script == "mixed":
        has_deva = "devanagari" in script_info.detected_scripts
        has_guj = "gujarati" in script_info.detected_scripts
        has_ben = "bengali" in script_info.detected_scripts
        has_lat = "latin" in script_info.detected_scripts

        if has_ben and has_lat:
            return LanguageDetectionResult(
                language="mixed",
                confidence=0.90,
                detection_method="multiscript_bengali_latin",
                is_mixed=True,
            )
        if has_guj and has_lat:
            return LanguageDetectionResult(
                language="mixed",
                confidence=0.90,
                detection_method="multiscript_gujarati_latin",
                is_mixed=True,
            )
        if has_deva and has_lat:
            # Check if Devanagari is Marathi or Hindi
            deva_tokens = [t for t in tokens if any(0x0900 <= ord(c) <= 0x097F for c in t)]
            sub_lang, _, _ = _detect_devanagari_language(text, deva_tokens)
            return LanguageDetectionResult(
                language="mixed",
                confidence=0.90,
                detection_method=f"multiscript_{sub_lang}_latin",
                is_mixed=True,
            )
        return LanguageDetectionResult(
            language="mixed",
            confidence=0.85,
            detection_method="multiscript_other",
            is_mixed=True,
        )

    # 2. Native Bengali Script
    if script_info.primary_script == "bengali":
        return LanguageDetectionResult(
            language="bn",
            confidence=0.98,
            detection_method="script_direct_bengali",
            is_mixed=False,
        )

    # 3. Native Gujarati Script
    if script_info.primary_script == "gujarati":
        return LanguageDetectionResult(
            language="gujarati",
            confidence=0.98,
            detection_method="script_direct_gujarati",
            is_mixed=False,
        )

    # 3. Native Devanagari Script (Hindi vs Marathi disambiguation)
    if script_info.primary_script == "devanagari":
        lang, conf, method = _detect_devanagari_language(text, tokens)
        return LanguageDetectionResult(
            language=lang,
            confidence=conf,
            detection_method=method,
            is_mixed=(lang == "mixed"),
        )

    # 4. Latin / Roman Script
    if script_info.primary_script == "latin":
        lang, conf, method, is_mix = _detect_roman_language(tokens)
        return LanguageDetectionResult(
            language=lang,
            confidence=conf,
            detection_method=method,
            is_mixed=is_mix,
        )

    # 5. Other or unknown script
    return LanguageDetectionResult(
        language="unknown",
        confidence=0.10,
        detection_method="unknown_script",
        is_mixed=False,
    )


def detect_script_type(text: str) -> str:
    """Backward-compatible helper returning legacy script type label."""
    if not text or not text.strip():
        return "unknown"
    script_info = detect_script(text)
    if script_info.primary_script in ("devanagari", "gujarati", "bengali"):
        return "native"
    if script_info.primary_script == "latin":
        return "roman"
    if script_info.primary_script == "mixed":
        return "mixed"
    return "unknown"


def detect_language_and_script(
    text: str,
    state_hint: Optional[str] = None,
) -> Tuple[str, str]:
    """Backward-compatible helper returning (language, script_type)."""
    script_type = detect_script_type(text)
    script_info = detect_script(text)
    res = detect_language(text, script_info=script_info)
    return res.language, script_type


def annotate_language_columns(df: Any) -> Any:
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

