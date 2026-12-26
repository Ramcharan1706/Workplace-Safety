"""Deterministic, conservative policy; highest-risk observed evidence takes precedence."""
from dataclasses import dataclass
from core.schemas import RiskLevel

@dataclass(frozen=True)
class Decision:
    rule_id: str
    status: str
    reason: str
    risk_level: RiskLevel

def evaluate(helmet: bool | None, vest: bool | None, near: bool | None) -> Decision:
    if near is True:
        return Decision("R1_MACHINERY_PROXIMITY", "Danger", "Potential image-space machinery hazard", RiskLevel.DANGER)
    if helmet is False:
        return Decision("R2_NO_HELMET", "Unsafe", "Helmet not detected in visible head region", RiskLevel.DANGER)
    if vest is False:
        return Decision("R3_NO_VEST", "Warning", "Vest not detected in visible torso region", RiskLevel.WARNING)
    unknown = [name for name,value in (("helmet",helmet),("vest",vest),("machinery",near)) if value is None]
    if unknown:
        return Decision("R0_UNKNOWN", "Unknown", "Not verified: "+", ".join(unknown), RiskLevel.UNKNOWN)
    return Decision("R4_OBSERVED_COMPLIANCE", "Safe", "PPE detected; no image-space proximity flag", RiskLevel.SAFE)
