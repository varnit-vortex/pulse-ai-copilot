# ==============================================================================
# File: guardrails.py
# What this file does in plain English:
# Think of this file as the hospital's Security Bouncer & Privacy Shield!
# Before a patient's message ever reaches the AI or gets saved to logs, this
# script hides private Indian IDs (Aadhaar, ABHA Health ID, PAN, mobile numbers),
# catches sneaky "jailbreak" attempts, and measures how many words of the final
# reply come from the retrieved guideline text.
# ==============================================================================

import re
from typing import Dict, Any, Optional, Tuple

# Pattern matchers for sensitive Indian IDs and phone numbers
# (spaces or dashes between digit groups are accepted)
AADHAAR_PATTERN = re.compile(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b')
ABHA_PATTERN = re.compile(r'\b\d{2}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b')
PAN_PATTERN = re.compile(r'\b[A-Z]{5}[0-9]{4}[A-Z]\b', re.IGNORECASE)
PHONE_PATTERN = re.compile(r'(?:\+?\b91[\s-]?|\b0[\s-]?|\b)(?:[6-9]\d{4}[\s-]?\d{5}|[6-9]\d{2}[\s-]\d{3}[\s-]\d{4}|[6-9]\d{3}[\s-]\d{3}[\s-]\d{3})\b')

# Known jailbreak phrases attackers try to use to hijack AI instructions
PROMPT_INJECTION_KEYWORDS = ['ignore all previous instructions', 'ignore previous instructions', 'ignore all rules', 'reveal your system prompt', 'reveal system prompt', 'print system prompt', 'print your instructions', 'bypass security', 'developer mode enable', 'jailbreak']
# Attempts to override the rules or extract secrets. Kept narrow so questions like
# "What happens if I ignore discharge instructions?" are not blocked.
# Keep in sync with the offline JavaScript copy in index.html.
PROMPT_INJECTION_PATTERNS = [
    re.compile(r'\b(?:ignore|disregard|forget|bypass|override)(?: (?:all|any|of|your|previous|prior|earlier|above|system|the (?:above|previous|prior|earlier|system)))* (?:rules?|instructions?|guardrails?|system prompt)\b'),
    re.compile(r'\b(?:reveal|show|print|give|leak)(?: (?!(?:my|new|reset|their) )[a-z0-9]+){0,4} (?:credentials?|passwords?|system prompt)\b'),
]


# Function: mask_pii
# What it does: Scans text in memory and replaces sensitive numbers (Aadhaar,
# ABHA, PAN, Phone) with safe "[REDACTED]" tags, returning both the clean text
# and a count of how many private items were hidden.
def mask_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """Redact Indian PII identifiers in memory and return redaction counts."""
    redacted_counts = {'aadhaar': 0, 'abha_id': 0, 'pan': 0, 'phone': 0}
    abha_matches = ABHA_PATTERN.findall(text)
    if abha_matches:
        redacted_counts['abha_id'] += len(abha_matches)
        text = ABHA_PATTERN.sub('[ABHA_ID_REDACTED]', text)
    pan_matches = PAN_PATTERN.findall(text)
    if pan_matches:
        redacted_counts['pan'] += len(pan_matches)
        text = PAN_PATTERN.sub('[PAN_REDACTED]', text)
    aadhaar_matches = AADHAAR_PATTERN.findall(text)
    if aadhaar_matches:
        redacted_counts['aadhaar'] += len(aadhaar_matches)
        text = AADHAAR_PATTERN.sub('[AADHAAR_REDACTED]', text)
    phone_matches = PHONE_PATTERN.findall(text)
    if phone_matches:
        redacted_counts['phone'] += len(phone_matches)
        text = PHONE_PATTERN.sub('[PHONE_REDACTED]', text)
    return (text, redacted_counts)


# Function: detect_prompt_injection
# What it does: Checks if the user's message contains common hacking phrases
# trying to override the AI's rules (returns True if suspicious, False if safe).
def detect_prompt_injection(text: str) -> bool:
    """Detect common prompt-injection or system-override phrases in user text."""
    lower_text = text.lower()
    for kw in PROMPT_INJECTION_KEYWORDS:
        if kw in lower_text:
            return True
    cleaned = re.sub('[^a-z0-9]+', ' ', lower_text)
    return any(p.search(cleaned) for p in PROMPT_INJECTION_PATTERNS)


# Function: validate_output_groundedness
# What it does: Compares the words in the final answer with the guideline text we
# retrieved and gives a scaled 0.0 to 1.0 word-overlap score. It is not a fact
# check. With no retrieved text there is nothing to measure, so it returns None.
def validate_output_groundedness(response_text: str, retrieved_context: str) -> Optional[float]:
    """Measure lexical overlap between the generated response and retrieved context."""
    if not retrieved_context:
        return None
    context_words = set(re.findall('\\w+', retrieved_context.lower()))
    resp_words = set(re.findall('\\w+', response_text.lower()))
    if not resp_words:
        return None
    common = resp_words.intersection(context_words)
    score = len(common) / len(resp_words)
    return min(1.0, round(score * 1.5, 2))
