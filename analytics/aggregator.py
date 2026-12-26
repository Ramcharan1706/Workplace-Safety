"""Separate track counts, observed assessment coverage and incident counts."""
from collections import Counter, deque
from core.schemas import FrameResult, RiskLevel

class SafetyAnalytics:
    def __init__(self) -> None:
        self.tracks = set()
        self.frames = 0
        self.person_frames = 0
        self.no_worker_frames = 0
        self.full_checks = 0
        self.status_counts = Counter()
        self.ppe = {k: Counter() for k in ("helmet","vest")}
        self.machinery_exposure = 0
        self.machinery_danger = 0
        self.event_counts = Counter()
        self.score_trend = deque(maxlen=240)
        self.compliance_trend = deque(maxlen=240)

    def update(self,result: FrameResult) -> None:
        self.frames += 1
        self.no_worker_frames += not result.assessments
        for a in result.assessments:
            self.tracks.add(a.person_id)
            self.person_frames += 1
            self.full_checks += None not in (a.has_helmet,a.has_vest,a.near_machinery)
            self.status_counts[a.status] += 1
            self.ppe["helmet"][a.has_helmet] += 1
            self.ppe["vest"][a.has_vest] += 1
            self.machinery_exposure += a.nearest_machinery_distance is not None
            self.machinery_danger += a.near_machinery is True
        self.event_counts.update(e.rule_triggered for e in result.violations)
        scores = [a.score for a in result.assessments if a.score is not None]
        if scores:
            self.score_trend.append((result.timestamp.isoformat(),sum(scores)/len(scores)))
        if result.assessments and any(a.status != "Unknown" for a in result.assessments):
            self.compliance_trend.append((result.timestamp.isoformat(),
                100*sum(a.status=="Safe" for a in result.assessments)/len(result.assessments)))

    def compliance_rate(self):
        if not self.person_frames or self.status_counts["Unknown"] == self.person_frames:
            return None
        # Confirmed safe assessments / all observations, including unknown.
        return self.status_counts["Safe"]/self.person_frames

    def _ppe_rate(self,kind):
        checks = self.ppe[kind]
        denom = checks[True]+checks[False]
        return checks[True]/denom if denom else None

    def live_metrics(self):
        return self.summary(include_trends=False)

    def summary(self,include_trends=True):
        safe = self.status_counts["Safe"]
        unknown = self.status_counts["Unknown"]
        if self.status_counts["Danger"] or self.status_counts["Unsafe"]:
            verdict,reason = "Unsafe","Potential high-risk condition observed"
        elif self.status_counts["Warning"]:
            verdict,reason = "Warning","Potential PPE violation observed"
        elif not self.person_frames or unknown:
            verdict,reason = "Inconclusive","No workers detected or one or more checks unverified"
        else:
            verdict,reason = "Observed compliant","All observed checks passed; not a safety certification"
        result = {
            "frames_processed":self.frames,"total_workers_detected":len(self.tracks),
            "person_observations":self.person_frames,"no_worker_frames": self.no_worker_frames,
            "total_violations":sum(self.event_counts.values()),"total_safe_assessments":safe,
            "total_unknown_assessments":unknown,"status_counts":dict(self.status_counts),
            "compliance_rate":self.compliance_rate(),
            "assessment_coverage":self.full_checks/self.person_frames if self.person_frames else None,
            "helmet_compliance_rate":self._ppe_rate("helmet"),"vest_compliance_rate":self._ppe_rate("vest"),
            "helmet_check_coverage":1-self.ppe["helmet"][None]/self.person_frames if self.person_frames else None,
            "vest_check_coverage":1-self.ppe["vest"][None]/self.person_frames if self.person_frames else None,
            "machinery_exposure_count":self.machinery_exposure,"machinery_danger_count":self.machinery_danger,
            "violation_distribution":dict(self.event_counts),"session_verdict":verdict,"session_reason":reason,
        }
        if include_trends:
            result.update(score_trend=list(self.score_trend),compliance_trend=list(self.compliance_trend))
        return result
