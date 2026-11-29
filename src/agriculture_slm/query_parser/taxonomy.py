"""Taxonomy definition and dataset label mapping for Task 1 Query Understanding.

Maps noisy raw KCC QueryType and Category fields into the standard 12-category taxonomy:
- disease
- pest
- fertilizer
- irrigation
- weather
- soil
- seed
- weed
- government_scheme
- market_price
- general_advisory
- unknown
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set

VALID_CATEGORIES: Set[str] = {
    "disease",
    "pest",
    "fertilizer",
    "irrigation",
    "weather",
    "soil",
    "seed",
    "weed",
    "government_scheme",
    "market_price",
    "general_advisory",
    "unknown",
}

# Mapping from raw KCC QueryType strings to primary target taxonomy
QUERY_TYPE_TO_TAXONOMY: Dict[str, str] = {
    "Fertilizer Use and Availability": "fertilizer",
    "Nutrient Management": "fertilizer",
    "Bio-Pesticides and Bio-Fertilizers": "fertilizer",
    "Weather": "weather",
    "Sowing Time and Weather": "weather",
    "Market Information": "market_price",
    "Weed Management": "weed",
    "Seeds": "seed",
    "Seeds and Planting Material": "seed",
    "Varieties": "seed",
    "Vegetative Propagation and Tissue Culture": "seed",
    "Water Management": "irrigation",
    "Water Management Micro Irrigation": "irrigation",
    "Soil Testing": "soil",
    "Field Preparation": "general_advisory",
    "Cultural Practices": "general_advisory",
    "Nursery Management": "general_advisory",
    "Agriculture Mechanization": "general_advisory",
    "Organic Farming": "general_advisory",
    "Storage": "general_advisory",
    "Post Harvest Preservation": "general_advisory",
    "Post Harvest Management Cleaning Grading Packaging Food Processing Cool Chain etc": "general_advisory",
    "Crop Insurance": "government_scheme",
    "Government Schemes": "government_scheme",
    "Training and Exposure Visits": "general_advisory",
    # Note: 'Plant Protection' in raw KCC conflates disease and pest.
    # It is disambiguated via query text content (symptoms/pathogens vs insects/pests).
}


def map_raw_kcc_to_taxonomy(
    query_type: Optional[str],
    query_category: Optional[str] = None,
    query_text: Optional[str] = None,
) -> str:
    """Map raw KCC dataset fields to our standard taxonomy.

    Args:
        query_type: Raw QueryType string from KCC (e.g. 'Nutrient Management', 'Plant Protection').
        query_category: Raw Category string (e.g. 'Cereals', 'Vegetables').
        query_text: Optional cleaned query text for disambiguating 'Plant Protection'.

    Returns:
        One of the 12 valid taxonomy strings.
    """
    qt = (query_type or "").strip()
    if not qt or qt.isdigit() or qt in ("0", "9999", "Others", "Other"):
        return "unknown"

    if qt in QUERY_TYPE_TO_TAXONOMY:
        return QUERY_TYPE_TO_TAXONOMY[qt]

    if qt == "Plant Protection":
        # Disambiguate Plant Protection into disease, pest, or weed using query text
        if query_text:
            low = query_text.lower()
            # Weed cues
            if any(w in low for w in ("weed", "kharpadwar", "nindai", "kharpatwar")):
                return "weed"
            # Disease cues
            if any(w in low for w in ("blight", "rust", "rot", "wilt", "mosaic", "mildew", "canker", "spot", "rog", "karpa", "peeli", "pili", "pila", "yellow", "sukha", "fungus")):
                return "disease"
            # Pest cues
            if any(w in low for w in ("borer", "thrips", "aphid", "mite", "whitefly", "caterpillar", "grub", "larva", "illi", "elli", "keeda", "kida", "keet", "insect", "sucking")):
                return "pest"
        # If ambiguous within Plant Protection, general pest/disease default to disease/pest
        return "disease"

    return "unknown"
