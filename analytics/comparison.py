"""Compare normalized session metrics, not raw counts across unequal workloads."""
def compare_periods(before: dict, after: dict) -> dict:
    def event_rate(x):
        n=x.get("person_observations",0)
        return 100*x.get("total_violations",0)/n if n else None
    def delta(a,b):
        return b-a if a is not None and b is not None else None
    return {"event_rate_before":event_rate(before),"event_rate_after":event_rate(after),
            "event_rate_delta":delta(event_rate(before),event_rate(after)),
            "compliance_delta":delta(before.get("compliance_rate"),after.get("compliance_rate")),
            "coverage_delta":delta(before.get("assessment_coverage"),after.get("assessment_coverage"))}
