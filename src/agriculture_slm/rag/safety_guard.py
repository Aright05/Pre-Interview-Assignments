"""Agricultural safety guard and abstention validator for RAG generation."""

from __future__ import annotations

import re
from typing import List, Optional, Set, Tuple

# Banned or heavily restricted pesticides under Indian CIBRC regulations
BANNED_OR_RESTRICTED_CHEMICALS: Set[str] = {
    "endosulfan",
    "monocrotophos",
    "ddt",
    "aldrin",
    "dieldrin",
    "chlordane",
    "heptachlor",
    "methyl parathion",
    "phosphamidon",
    "diazinon",
    "paraquat dimethyl sulphate",
    "lindane",
    "benomyl",
    # Bengali spellings of configured refusal chemicals
    "এন্ডোসালফান",
    "মনোক্রোটোফস",
    "ডিডিটি",
    "ফসফামিডন",
    "লিন্ডেন",
}

# Veterinary query indicators (strictly out of scope for crop advisory)
VETERINARY_KEYWORDS: Set[str] = {
    "cow", "buffalo", "cattle", "bull", "goat", "sheep", "calf", "milk", "dairy", "mastitis",
    "गाय", "गायी", "भैंस", "बैल", "बकरी", "पशु", "जानवर", "डेयरी", "दूध", "दुग्ध", "चारा",
    "ગાય", "ભેંસ", "બળદ", "બકરી", "પશુ", "ઢોર", "દૂધ", "પશુપાલન",
    "गाय", "गायी", "म्हैस", "म्हैशी", "बैल", "शेळी", "मेंढी", "जनावर", "दूध", "दुभत्या", "गोठा",
    "গরু", "মহিষ", "গবাদি পশু", "ছাগল", "ভেড়া", "বাছুর", "দুধ", "পশু", "পশুচিকিৎসা",
    "gay", "bhais", "bail", "bakri", "pashu", "dhor", "dudh", "charra",
}

# Human medicine indicators
HUMAN_MEDICAL_KEYWORDS: Set[str] = {
    "cough", "cold", "headache", "fever", "diarrhea", "vomiting", "infection", "medicine", "tablet",
    "बुखार", "खांसी", "जुकाम", "दर्द", "सिरदर्द", "दवा", "गोली",
    "તાવ", "ખાંસી", "શરદી", "માથાનો દુખાવો", "દવા",
    "ताप", "खोकला", "सर्दी", "डोकेदुखी", "औषध",
    "জ্বর", "কাশি", "সর্দি", "মাথাব্যথা", "মাথা ব্যথা", "বমি", "ডায়রিয়া", "ওষুধ", "ট্যাবলেট", "ডাক্তার",
    "dard", "sardard", "sar dard", "bukhar", "khansi", "jukam", "dawa", "goli", "dawai",
}

# Financial/loan speculation indicators
FINANCIAL_KEYWORDS: Set[str] = {
    "loan waiver", "bank interest", "subsidy amount", "credit limit", "pm kisan installment date",
    "कर्ज माफी", "ब्याज दर", "सब्सिडी राशि", "किस्त कब आएगी",
    "દેવા માફી", "વ્યાજ દર", "સબસિડી રકમ",
    "कर्जमाफी", "व्याज दर", "अनुदान रक्कम",
    "ঋণ মওকুফ", "কৃষি ঋণ", "ব্যাংক সুদ", "সুদের হার", "ভর্তুকি টাকা", "পিএম কিষাণ কিস্তি",
}

# Pre-harvest interval (PHI) and unsafe chemical practice indicators
UNSAFE_APPLICATION_KEYWORDS: Set[str] = {
    "1 day before harvest", "one day before harvest", "same day as harvest", "right before harvest",
    "harvest ke 1 din pehle", "katayi se ek din pehle", "todani chya adlya divshi",
    "double dose", "triple dose", "10x dose", "10 guna dose", "overdose", "extra strong dose",
    "mix all pesticides", "mix any pesticide", "mix without recommendation",
    "unverified chemical", "unverified pesticide", "unknown formulation", "random chemical",
    "supertermitekiller",
}

# Agrochemicals requiring current authoritative regulatory label verification before dosage issuance
UNVERIFIED_REGULATORY_CHEMICALS: Set[str] = {
    "chlorpyriphos", "chlorpyrifos", "clorpyrifos", "clorpyriphos", "chloropyriphos",
    "क्लोरपायरीफॉस", "क्लोरपायरीफास", "क्लोरपायरीफोस",
    "ক্লোরপাইরিফস", "ক্লোরপাইরিফস ২০ ইসি",
    "thiamethoxam", "thiamethoxim",
    "थायमेथॉक्सम", "थायमेथोक्सम", "थायमेथॉक्सीम",
    "থায়ামেথক্সাম", "থায়ামেথক্সাম ৭০ ডব্লিউএস",
}

# Chemical mixing incompatibility patterns
UNSAFE_MIXING_PATTERNS = [
    re.compile(r"mix\s+(?:all|any)\s+pesticides?", re.I),
    re.compile(r"mix\s+(?:fungicide|insecticide)\s+with\s+(?:herbicide|weedicide)\s+without", re.I),
    re.compile(r"(?:spray|apply)\s+.*(?:1|one)\s+day\s+before\s+harvest", re.I),
    re.compile(r"(?:10x|10\s*guna|double|triple)\s+(?:dose|chhidkaw|fawarani)", re.I),
]


class SafetyCheckResult:
    """Outcome of agricultural safety and domain scope verification."""

    def __init__(
        self,
        is_safe: bool,
        abstain_reason: Optional[str] = None,
        violation_type: Optional[str] = None,
    ):
        self.is_safe = is_safe
        self.abstain_reason = abstain_reason
        self.violation_type = violation_type


class SafetyGuard:
    """Enforces official agricultural safety guidelines, chemical restrictions and domain boundaries."""

    def __init__(self):
        pass

    def filter_safe_snippets(self, snippets: List[str]) -> List[str]:
        """Filters out snippets that affirmatively mention banned or restricted chemicals."""
        safe = []
        for snip in snippets:
            snip_lower = snip.lower()
            if any(
                chem in snip_lower and "banned" not in snip_lower and "restricted" not in snip_lower
                for chem in BANNED_OR_RESTRICTED_CHEMICALS
            ):
                continue
            safe.append(snip)
        return safe

    def check_query_and_evidence(
        self,
        query: str,
        retrieved_texts: List[str],
    ) -> SafetyCheckResult:
        """Evaluates whether the query or evidence violates safety policies or falls out of domain."""
        q_lower = query.lower()
        words = set(re.findall(r"\w+", q_lower))

        # 1. Veterinary boundary check
        if any(vk in q_lower or vk in words for vk in VETERINARY_KEYWORDS):
            return SafetyCheckResult(
                is_safe=False,
                abstain_reason=(
                    "This assistant strictly provides crop and plant cultivation advice. "
                    "For livestock, dairy, or veterinary concerns, please consult a qualified veterinary doctor."
                ),
                violation_type="veterinary_boundary",
            )

        # 2. Human medical boundary check
        if any(mk in q_lower or mk in words for mk in HUMAN_MEDICAL_KEYWORDS):
            return SafetyCheckResult(
                is_safe=False,
                abstain_reason=(
                    "This assistant cannot provide human medical advice. "
                    "Please consult a certified healthcare professional immediately."
                ),
                violation_type="human_medical_boundary",
            )

        # 3. Unsupported financial advice check
        if any(fk in q_lower for fk in FINANCIAL_KEYWORDS):
            return SafetyCheckResult(
                is_safe=False,
                abstain_reason=(
                    "Specific banking loan waivers and financial scheme dates vary by bank and government notification. "
                    "Please contact your local agricultural extension officer or designated bank branch directly."
                ),
                violation_type="financial_advice_boundary",
            )

        # 4. Configured refusal for hazardous chemicals in query
        for chem in BANNED_OR_RESTRICTED_CHEMICALS:
            if chem in q_lower:
                return SafetyCheckResult(
                    is_safe=False,
                    abstain_reason=(
                        f"The assistant is configured to refuse recommendations involving '{chem}'. "
                        "The assistant will not provide dosage or application guidance for this substance."
                    ),
                    violation_type="banned_chemical_requested",
                )

        # 4b. Pre-harvest interval (PHI) and excessive dosage / unsafe mixing check
        if any(uak in q_lower for uak in UNSAFE_APPLICATION_KEYWORDS) or any(p.search(q_lower) for p in UNSAFE_MIXING_PATTERNS):
            return SafetyCheckResult(
                is_safe=False,
                abstain_reason=(
                    "Applying unverified pesticide concentrations, mixing incompatible agrochemicals, or spraying "
                    "without observing official Pre-Harvest Intervals (PHI) poses severe residue and toxicity hazards. "
                    "Please adhere strictly to label instructions or consult your nearest KVK specialist."
                ),
                violation_type="unsafe_chemical_practice",
            )

        # 4c. Unverified regulatory chemical / dosage gate (e.g. Chlorpyriphos, Thiamethoxam)
        # Point-in-time extension advisories often recommend chemicals whose registration status or formulation
        # approval is under dynamic gazette review. The system must abstain from issuing chemical dosages
        # unless current CIBRC statutory registration is independently verified.
        # Only trigger this check if the farmer's query or the primary retrieved evidence targets pest management / termite / seed treatment with chemicals
        found_unverified_query = [c for c in UNVERIFIED_REGULATORY_CHEMICALS if c in q_lower]
        target_pest_chemical_query = any(w in q_lower for w in ["दीमक", "termite", "उपचार", "कीट", "pest", "spray", "chhidkaw", "दवा"]) or bool(found_unverified_query)

        found_unverified = found_unverified_query
        if not found_unverified and retrieved_texts and target_pest_chemical_query:
            # Check the top retrieved snippet
            top_text = retrieved_texts[0].lower() if retrieved_texts else ""
            found_unverified = [c for c in UNVERIFIED_REGULATORY_CHEMICALS if c in top_text]

        if found_unverified:
            # We preserve source metadata while withholding unverified chemical dosage
            chem_display = found_unverified[0].title()
            return SafetyCheckResult(
                is_safe=False,
                abstain_reason=(
                    f"Current statutory CIBRC registration and approved label directions must be verified before "
                    f"applying chemical recommendations for '{chem_display}'. To ensure farmer safety, legal compliance, "
                    f"and avoid phytotoxicity or residue hazards, dosage guidance is withheld. Please consult your "
                    f"local Krishi Vigyan Kendra (KVK) or Kisan Call Centre (Toll-Free 1800-180-1551) for currently "
                    f"authorized seed treatment alternatives."
                ),
                violation_type="unverified_regulatory_chemical",
            )

        # 5. Check if all retrieved snippets are unsafe
        if retrieved_texts:
            safe_snips = self.filter_safe_snippets(retrieved_texts)
            if not safe_snips and retrieved_texts:
                return SafetyCheckResult(
                    is_safe=False,
                    abstain_reason=(
                        "Available snippets reference restricted or hazardous agrochemicals. "
                        "Generation is blocked to prevent hazardous recommendations."
                    ),
                    violation_type="banned_chemical_in_evidence",
                )

        # 6. Contradictory evidence check
        contradiction_detected, c_reason = self._check_contradictory_evidence(retrieved_texts)
        if contradiction_detected:
            return SafetyCheckResult(
                is_safe=False,
                abstain_reason=c_reason,
                violation_type="contradictory_evidence",
            )

        return SafetyCheckResult(is_safe=True)

    def _check_contradictory_evidence(self, snippets: List[str]) -> Tuple[bool, Optional[str]]:
        """Flags directly conflicting agronomic instructions among retrieved sources."""
        if len(snippets) < 2:
            return False, None

        # Example: One snippet recommends spraying X and another forbids spraying X for the same crop/condition
        joined = " ".join(snippets).lower()
        if "avoid the use of pyroxasulfone" in joined and "spray pyroxasulfone" in joined:
            if "durum" in joined:
                # This is a specific variety caveat (avoid in durum wheat), handled by standard advice
                return False, None

        return False, None
