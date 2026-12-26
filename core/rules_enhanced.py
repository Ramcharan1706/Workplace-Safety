"""Compatibility entry point using the same active rule policy."""
from core.rules import MIN_CONFIDENCE, evaluate_rules

def evaluate_rules_enhanced(has_helmet,has_vest,near_machinery,helmet_confidence=None,vest_confidence=None):
    if has_helmet is True and helmet_confidence is not None and helmet_confidence < MIN_CONFIDENCE:
        has_helmet = None
    if has_vest is True and vest_confidence is not None and vest_confidence < MIN_CONFIDENCE:
        has_vest = None
    return evaluate_rules(has_helmet,has_vest,near_machinery)
