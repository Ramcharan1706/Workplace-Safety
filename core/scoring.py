"""Only complete evidence receives a numeric score; unknown is never safe."""
from core.schemas import RiskLevel
from core.config import SCORE_HELMET, SCORE_VEST, SCORE_SAFE_DISTANCE, SCORE_PENALTY_WARNING, SCORE_PENALTY_DANGER

def compute_safety_score(has_helmet: bool | None, has_vest: bool | None,
                         safe_distance: bool | None, risk_level: RiskLevel) -> int | None:
    if None in (has_helmet, has_vest, safe_distance):
        return None
    score = SCORE_HELMET*has_helmet + SCORE_VEST*has_vest + SCORE_SAFE_DISTANCE*safe_distance
    if risk_level == RiskLevel.DANGER:
        score -= SCORE_PENALTY_DANGER
    elif risk_level == RiskLevel.WARNING:
        score -= SCORE_PENALTY_WARNING
    return max(0,min(100,score))
