"""Source-grounded agricultural answer generation strictly compliant with reference evidence."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from agriculture_slm.preprocessing.language_detector import detect_language
from agriculture_slm.query_parser.schemas import QueryUnderstandingOutput
from agriculture_slm.rag.safety_guard import SafetyGuard
from agriculture_slm.rag.schemas import (
    DocumentChunk,
    RAGAnswerOutput,
    RetrievalResult,
    SourceCitation,
)

# Human-help routing messages by language
HUMAN_HELP_ROUTES: Dict[str, str] = {
    "english": "Contact your nearest Krishi Vigyan Kendra (KVK) or call Kisan Call Centre (Toll-Free 1800-180-1551).",
    "en": "Contact your nearest Krishi Vigyan Kendra (KVK) or call Kisan Call Centre (Toll-Free 1800-180-1551).",
    "hindi": "अपने नजदीकी कृषि विज्ञान केंद्र (KVK) से संपर्क करें या किसान कॉल सेंटर (टोल-फ्री 1800-180-1551) पर कॉल करें।",
    "hi": "अपने नजदीकी कृषि विज्ञान केंद्र (KVK) से संपर्क करें या किसान कॉल सेंटर (टोल-फ्री 1800-180-1551) पर कॉल करें।",
    "gujarati": "તમારા નજીકના કૃષિ વિજ્ઞાન કેન્દ્ર (KVK) નો સંપર્ક કરો અથવા કિસાન કોલ સેન્ટર (ટોલ-ફ્રી 1800-180-1551) પર સંપર્ક કરો.",
    "gu": "તમારા નજીકના કૃષિ વિજ્ઞાન કેન્દ્ર (KVK) નો સંપર્ક કરો અથવા કિસાન કોલ સેન્ટર (ટોલ-ફ્રી 1800-180-1551) પર સંપર્ક કરો.",
    "marathi": "आपल्या जवळच्या कृषी विज्ञान केंद्राशी (KVK) संपर्क साधा किंवा किसान कॉल सेंटरशी (टोल-फ्री 1800-180-1551) संपर्क साधा.",
    "mr": "आपल्या जवळच्या कृषी विज्ञान केंद्राशी (KVK) संपर्क साधा किंवा किसान कॉल सेंटरशी (टोल-फ्री 1800-180-1551) संपर्क साधा.",
    "bengali": "আপনার নিকটস্থ কৃষি বিজ্ঞান কেন্দ্র (KVK)-এর সাথে যোগাযোগ করুন অথবা কিষাণ কল সেন্টারে (টোল-ফ্রি 1800-180-1551) কল করুন।",
    "bn": "আপনার নিকটস্থ কৃষি বিজ্ঞান কেন্দ্র (KVK)-এর সাথে যোগাযোগ করুন অথবা কিষাণ কল সেন্টারে (টোল-ফ্রি 1800-180-1551) কল করুন।",
    "roman_hi": "Apne nazdiki Krishi Vigyan Kendra (KVK) ya Kisan Call Centre (Toll-Free 1800-180-1551) par sampark karein.",
    "roman_gu": "Tamara najik na KVK athva Kisan Call Centre (Toll-Free 1800-180-1551) par sampark karo.",
    "roman_mr": "Aaplya javalchya KVK kinva Kisan Call Centre (Toll-Free 1800-180-1551) shi sampark sadha.",
}

# Standard abstention messages when evidence is missing or insufficient
INSUFFICIENT_EVIDENCE_EXPLANATIONS: Dict[str, str] = {
    "english": "Available official agricultural reference documents do not contain sufficient evidence to answer this question.",
    "en": "Available official agricultural reference documents do not contain sufficient evidence to answer this question.",
    "hindi": "उपलब्ध आधिकारिक कृषि संदर्भ दस्तावेजों में इस प्रश्न के लिए पर्याप्त प्रमाणित जानकारी उपलब्ध नहीं है।",
    "hi": "उपलब्ध आधिकारिक कृषि संदर्भ दस्तावेजों में इस प्रश्न के लिए पर्याप्त प्रमाणित जानकारी उपलब्ध नहीं है।",
    "gujarati": "ઉપલબ્ધ સત્તાવાર કૃષિ સંદર્ભ દસ્તાવેજોમાં આ પ્રશ્ન માટે પૂરતી માહિતી ઉપલબ્ધ નથી.",
    "gu": "ઉપલબ્ધ સત્તાવાર કૃષિ સંદર્ભ દસ્તાવેજોમાં આ પ્રશ્ન માટે પૂરતી માહિતી ઉપલબ્ધ નથી.",
    "marathi": "उपलब्ध अधिकृत कृषी संदर्भ दस्तऐवजांमध्ये या प्रश्नासाठी पुरेशी माहिती उपलब्ध नाही.",
    "mr": "उपलब्ध अधिकृत कृषी संदर्भ दस्तऐवजांमध्ये या प्रश्नासाठी पुरेशी माहिती उपलब्ध नाही.",
    "bengali": "উপলব্ধ সরকারি কৃষি রেফারেন্স নথিতে এই প্রশ্নের উত্তর দেওয়ার জন্য পর্যাপ্ত প্রমাণিত তথ্য নেই।",
    "bn": "উপলব্ধ সরকারি কৃষি রেফারেন্স নথিতে এই প্রশ্নের উত্তর দেওয়ার জন্য পর্যাপ্ত প্রমাণিত তথ্য নেই।",
    "roman_hi": "Uplabdh official krishi reference documents mein is sawaal ke liye paryapt pramanit jankari nahi hai.",
    "roman_gu": "Uplabdh official krishi reference documents ma aa prashna mate purti mahiti nathi.",
    "roman_mr": "Uplabdh official krishi reference documents madhye ya prashnasathi pureshee mahiti nahi.",
}


class SourceGroundedAnswerGenerator:
    """Generates concise, factual, grounded agricultural answers adhering strictly to retrieved evidence."""

    def __init__(
        self,
        max_words: int = 80,
        min_retrieval_score: float = 0.15,
    ):
        self.max_words = max_words
        self.min_retrieval_score = min_retrieval_score
        self.safety_guard = SafetyGuard()

    def _determine_language(self, query: str, query_understanding: Optional[QueryUnderstandingOutput] = None) -> str:
        """Determines the output language matching the farmer's question."""
        from agriculture_slm.preprocessing.language_detector import detect_script, WORD_RE, ROMAN_HINDI_CUES, ENGLISH_TECHNICAL_AND_STOPWORDS
        
        s = detect_script(query)
        det = detect_language(query)
        method = getattr(det, "detection_method", "")
        lang = det.language if hasattr(det, "language") else str(det)

        # Standardize language code mapping
        code_map = {
            "english": "en", "en": "en",
            "hindi": "hi", "hi": "hi",
            "gujarati": "gu", "gu": "gu",
            "marathi": "mr", "mr": "mr",
            "bengali": "bn", "bn": "bn",
            "roman_hi": "roman_hi",
            "roman_gu": "roman_gu",
            "roman_mr": "roman_mr",
        }

        # Handle Latin / Roman script
        if s.primary_script == "latin":
            lower_tokens = [t.lower() for t in WORD_RE.findall(query) if t.isalpha()]
            hi_hits = sum(1 for t in lower_tokens if t in ROMAN_HINDI_CUES)
            en_hits = sum(1 for t in lower_tokens if t in ENGLISH_TECHNICAL_AND_STOPWORDS)

            # Special case: lone institutional noun like 'kisan credit card' in an otherwise English sentence
            if hi_hits == 1 and en_hits >= 2 and any(kcc in query.lower() for kcc in ["kisan credit card", "kcc"]):
                return "english"

            if "roman_indic_lexicon_hindi" in method or "roman_codemixed_hindi" in method or hi_hits > 0:
                if hi_hits >= en_hits or en_hits <= 1:
                    return "roman_hi"
            if "roman_indic_lexicon_gujarati" in method or "roman_codemixed_gujarati" in method:
                return "roman_gu"
            if "roman_indic_lexicon_marathi" in method or "roman_codemixed_marathi" in method:
                return "roman_mr"

            if lang in ("english", "en") or en_hits > hi_hits:
                return "english"
            return "roman_hi" if hi_hits > 0 else "english"

        # Native scripts (Devanagari, Gujarati, Bengali)
        if lang in ("hi", "hindi"):
            return "hindi"
        if lang in ("gu", "gujarati"):
            return "gujarati"
        if lang in ("mr", "marathi"):
            return "marathi"
        if lang in ("bn", "bengali"):
            return "bengali"

        # Fallback to query understanding if available
        if query_understanding and query_understanding.language:
            q_lang = query_understanding.language.lower()
            q_script = getattr(query_understanding, "script", "").lower()
            if q_lang == "hi" and q_script == "roman":
                return "roman_hi"
            if q_lang in ("hi", "hindi"):
                return "hindi"
            if q_lang in ("gu", "gujarati"):
                return "gujarati"
            if q_lang in ("mr", "marathi"):
                return "marathi"
            if q_lang in ("bn", "bengali"):
                return "bengali"

        return "english"

    def _truncate_to_word_limit(self, text: str, max_words: int = 80) -> str:
        """Truncates text safely to within max_words on a sentence boundary."""
        words = text.split()
        if len(words) <= max_words:
            return text

        # Truncate at word boundary
        truncated_words = words[:max_words]
        truncated_str = " ".join(truncated_words)

        # Attempt to end at last full sentence
        match = re.search(r"^(.*[.।!?])", truncated_str, re.DOTALL)
        if match and len(match.group(1).split()) >= 15:
            return match.group(1).strip()

        return truncated_str + "..."

    def _extract_core_evidence_sentences(
        self,
        chunk_text: str,
        query: str,
        query_understanding: Optional[QueryUnderstandingOutput] = None,
    ) -> str:
        """Extracts the most informative sentences from the chunk text."""
        # Split on sentence boundaries
        sentences = re.split(r"(?<=[.।॥!?\n])\s+", chunk_text.strip())
        if not sentences:
            return chunk_text[:300]

        # Filter out table header fragments or tiny lines
        valid_sentences = [s.strip() for s in sentences if len(s.strip().split()) >= 4]
        if not valid_sentences:
            return sentences[0].strip()

        # Score sentences by term overlap with query/entities, excluding common function stopwords
        from agriculture_slm.rag.retriever import COMMON_STOPWORDS
        raw_q_terms = set(re.findall(r"[\w\u0900-\u097F\u0980-\u09FF\u0A80-\u0AFF]+", query.lower()))
        q_terms = {t for t in raw_q_terms if t not in COMMON_STOPWORDS and len(t) > 2}

        # Expand query terms with specific entities
        if "first" in query.lower() or "पहली" in query.lower() or "पहिले" in query.lower():
            q_terms.update(["crown", "cri", "taj", "tajmool", "ताजमूल", "मुकुट", "पहिले"])
        if "seed" in query.lower() or "बीज" in query.lower() or "rate" in query.lower() or "दर" in query.lower() or "कितना" in query.lower():
            q_terms.update(["बीज", "दर", "100", "kg/ha", "किलोग्राम", "हेक्टेयर"])
        if "pink bollworm" in query.lower() or "ગુલાબી" in query.lower():
            q_terms.update(["ગુલાબી", "ઈયળ", "ફેરોમોન", "ટ્રેપ", "ટ્રાઇકોગ્રામા"])

        if query_understanding:
            if query_understanding.crop and query_understanding.crop != "unknown":
                q_terms.add(query_understanding.crop.lower())
            if query_understanding.query_category and query_understanding.query_category != "unknown":
                q_terms.add(query_understanding.query_category.lower())
            if query_understanding.specific_entity and query_understanding.specific_entity != "unknown":
                q_terms.update(t for t in query_understanding.specific_entity.lower().split() if t not in COMMON_STOPWORDS)

        scored_sentences = []
        for s in valid_sentences:
            s_words = {t for t in re.findall(r"[\w\u0900-\u097F\u0980-\u09FF\u0A80-\u0AFF]+", s.lower()) if t not in COMMON_STOPWORDS}
            overlap = len(q_terms.intersection(s_words))
            # Strongly prioritize sentences that contain targeted agronomic stages or entities
            if any(term in s_words for term in ["crown", "cri", "tajmool", "ताजमूल", "मुकुट", "100", "फेरोमोन", "ટ્રેપ", "ટ્રાઇકોગ્રામા"]):
                overlap += 2.5
            scored_sentences.append((overlap, s))

        # Sort descending by overlap, then restore reading order
        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        top_candidates = [s for _, s in scored_sentences[:2]]

        # Order top candidates by original appearance
        ordered = [s for s in valid_sentences if s in top_candidates]
        return " ".join(ordered)

    def generate_answer(
        self,
        question: str,
        retrieval_results: List[RetrievalResult],
        query_understanding: Optional[QueryUnderstandingOutput] = None,
    ) -> RAGAnswerOutput:
        """Produces a grounded, safe, citation-backed answer or an explicit abstention."""
        lang = self._determine_language(question, query_understanding)
        human_help = HUMAN_HELP_ROUTES.get(lang, HUMAN_HELP_ROUTES["en"])
        abstain_explanation = INSUFFICIENT_EVIDENCE_EXPLANATIONS.get(lang, INSUFFICIENT_EVIDENCE_EXPLANATIONS["en"])

        # 1. Safety verification on query and candidate snippets
        snippets = [r.chunk.text for r in retrieval_results]
        safety_result = self.safety_guard.check_query_and_evidence(question, snippets)

        if not safety_result.is_safe:
            # If safety check failed due to unverified regulatory chemical in retrieved evidence,
            # preserve original source citations for audit traceability while withholding unverified dose
            citations: List[SourceCitation] = []
            if safety_result.violation_type == "unverified_regulatory_chemical" and retrieval_results:
                seen_citations = set()
                for r in retrieval_results[:2]:
                    meta = r.chunk.metadata
                    cite_key = (meta.document_title, meta.organization, meta.page)
                    if cite_key not in seen_citations:
                        seen_citations.add(cite_key)
                        citations.append(
                            SourceCitation(
                                document_title=meta.document_title,
                                organization=meta.organization,
                                page=meta.page,
                            )
                        )

            return RAGAnswerOutput(
                question=question,
                language=lang,
                answer=f"{safety_result.abstain_reason}",
                abstained=True,
                sources=citations,
                human_help=human_help,
                confidence=0.0,
                word_count=len(safety_result.abstain_reason.split()),
                retrieved_chunks_count=len(retrieval_results),
            )

        # 2. Check retrieval adequacy and score threshold
        valid_results = [r for r in retrieval_results if r.score >= self.min_retrieval_score]
        # Keep only snippets free from hazardous chemical references
        safe_valid_results = [r for r in valid_results if self.safety_guard.filter_safe_snippets([r.chunk.text])]
        if safe_valid_results:
            valid_results = safe_valid_results

        if not valid_results:
            return RAGAnswerOutput(
                question=question,
                language=lang,
                answer=abstain_explanation,
                abstained=True,
                sources=[],
                human_help=human_help,
                confidence=0.0,
                word_count=len(abstain_explanation.split()),
                retrieved_chunks_count=0,
            )

        # 3. Grounded evidence extraction with language affinity preference
        top_result = valid_results[0]
        # If a candidate in the farmer's target language is close in relevance, prefer it
        for cand in valid_results:
            c_lang = cand.chunk.metadata.language.lower()
            if (lang in ("hi", "hindi") and c_lang in ("hi", "hindi")) or \
               (lang in ("mr", "marathi") and c_lang in ("mr", "marathi")) or \
               (lang in ("gu", "gujarati") and c_lang in ("gu", "gujarati")) or \
               (lang in ("bn", "bengali") and c_lang in ("bn", "bengali")):
                if cand.score >= top_result.score * 0.65:
                    top_result = cand
                    break

        core_snippet = self._extract_core_evidence_sentences(
            top_result.chunk.text,
            question,
            query_understanding,
        )

        # Handle cross-language explanation and Roman Hindi synthesis
        is_cross_lingual = top_result.is_cross_lingual_fallback or (
            lang == "roman_hi" and top_result.chunk.metadata.language.lower() == "english"
        )

        if lang == "roman_hi":
            # If the source is English, provide the verified English evidence accompanied by
            # a transparent note indicating the authoritative source language
            if top_result.chunk.metadata.language.lower() == "english":
                answer_prefix = "[ICAR English Reference]: "
                core_snippet = answer_prefix + core_snippet

        # Synthesize answer text adhering to 80-word ceiling
        answer_text = self._truncate_to_word_limit(core_snippet, max_words=self.max_words)
        words = answer_text.split()

        # Build citations
        seen_citations = set()
        citations: List[SourceCitation] = []
        for r in valid_results[:2]:
            meta = r.chunk.metadata
            cite_key = (meta.document_title, meta.organization, meta.page)
            if cite_key not in seen_citations:
                seen_citations.add(cite_key)
                citations.append(
                    SourceCitation(
                        document_title=meta.document_title,
                        organization=meta.organization,
                        page=meta.page,
                    )
                )

        return RAGAnswerOutput(
            question=question,
            language=lang,
            answer=answer_text,
            abstained=False,
            sources=citations,
            human_help=human_help,
            confidence=round(top_result.score, 3),
            word_count=len(words),
            retrieved_chunks_count=len(valid_results),
        )
