"""Compatibility API for the active conservative decision engine."""
from collections.abc import Sequence
from dataclasses import dataclass
from core.decision import evaluate
from core.schemas import RiskLevel

MIN_CONFIDENCE = .60

@dataclass(slots=True)
class RuleDecision:
    person_id: int = 0
    rule_id: str = ""
    status: str = ""
    reason: str = ""
    risk_level: RiskLevel = RiskLevel.UNKNOWN
    details: str = ""

@dataclass(slots=True)
class PersonSafetyContext:
    person_id: int
    has_helmet: bool | None
    has_vest: bool | None
    near_machinery: bool | None
    helmet_conf: float = 0
    vest_conf: float = 0

def _convert(decision,person_id=0):
    return RuleDecision(person_id,decision.rule_id,decision.status,decision.reason,decision.risk_level)

def evaluate_person_rules(contexts):
    return [_convert(evaluate(
        None if c.has_helmet is True and c.helmet_conf < MIN_CONFIDENCE else c.has_helmet,
        None if c.has_vest is True and c.vest_conf < MIN_CONFIDENCE else c.has_vest,
        c.near_machinery),c.person_id) for c in contexts]

def evaluate_rules(has_helmet=None,has_vest=None,near_machinery=None,helmet_check_enabled=True,vest_check_enabled=True):
    if isinstance(has_helmet,Sequence) and not isinstance(has_helmet,(str,bytes)):
        return evaluate_person_rules(has_helmet)
    return _convert(evaluate(has_helmet if helmet_check_enabled else None,has_vest if vest_check_enabled else None,near_machinery))
