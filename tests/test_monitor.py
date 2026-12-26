import tempfile
import unittest
from pathlib import Path
import numpy as np

from analytics.aggregator import SafetyAnalytics
from core.association import assign_ppe
from core.classes import canonical_label
from core.pipeline import SafetyPipeline
from core.schemas import Detection, RiskLevel
from core.session import MonitorRun
from core.decision import evaluate
from storage.database import Database, StorageError

PERSON = Detection("person",.95,(100,60,200,300))
HELMET = Detection("helmet",.93,(125,63,172,100))
VEST = Detection("vest",.9,(120,122,182,222))
MACHINE = Detection("machinery",.9,(195,150,290,350))
FRAME = np.zeros((480,640,3),dtype=np.uint8)

class FakeDetector:
    def __init__(self,classes,detections): self.classes,self.detections=classes,detections
    def available_classes(self): return self.classes
    def detect(self,frame): return self.detections

class PipelineTests(unittest.TestCase):
    def test_class_aliases(self):
        for raw,want in [("Worker","person"),("Yellow Hard-Hat","helmet"),("High visibility vest","vest"),
                         ("NO-Hardhat","no_helmet"),("forklift","machinery"),("guardrail","guardrail")]:
            self.assertEqual(canonical_label(raw),want)

    def test_no_ppe_model_not_safe_or_compliant(self):
        pipe=SafetyPipeline(FakeDetector(["person","machinery"],[PERSON]))
        result=pipe.process_frame(FRAME,"cam",1,source_kind="video")
        a=result.assessments[0]
        self.assertEqual(a.status,"Unknown")
        self.assertIsNone(a.has_helmet)
        self.assertIsNone(a.score)
        stats=SafetyAnalytics()
        stats.update(result)
        self.assertIsNone(stats.compliance_rate())
        self.assertEqual(stats.summary()["assessment_coverage"],0)
        self.assertEqual(stats.summary()["session_verdict"],"Inconclusive")

    def test_ground_truth_never_changes_prediction(self):
        pipe=SafetyPipeline(FakeDetector(["person"],[PERSON]))
        safe=pipe.process_frame(FRAME,"image-1",1,dataset_label="safe")
        unsafe=pipe.process_frame(FRAME,"image-2",1,dataset_label="unsafe")
        self.assertEqual(safe.assessments[0].status,unsafe.assessments[0].status)
        self.assertEqual(safe.assessments[0].status,"Unknown")
        pipe.detector.detections=[]
        result=pipe.process_frame(FRAME,"image-3",1,dataset_label="unsafe")
        self.assertFalse(result.assessments)
        self.assertFalse(result.violations)

    def test_machinery_danger_overrides_missing_ppe_classes(self):
        pipe=SafetyPipeline(FakeDetector(["person","machinery"],[PERSON,MACHINE]))
        result=pipe.process_frame(FRAME,"cam",1)
        self.assertEqual(result.assessments[0].status,"Danger")
        self.assertEqual(result.violations[0].rule_triggered,"R1_MACHINERY_PROXIMITY")
        self.assertEqual(result.assessments[0].nearest_machinery_distance,0)

    def test_partial_ppe_support_never_safe(self):
        pipe=SafetyPipeline(FakeDetector(["person","yellow_hard_hat","machinery"],[PERSON,HELMET]))
        a=pipe.process_frame(FRAME,"cam",1).assessments[0]
        self.assertTrue(a.has_helmet)
        self.assertIsNone(a.has_vest)
        self.assertEqual(a.status,"Unknown")

    def test_full_observed_compliance(self):
        pipe=SafetyPipeline(FakeDetector(["person","helmet","vest","machinery"],[PERSON,HELMET,VEST]))
        result=pipe.process_frame(FRAME,"cam",1)
        self.assertEqual(result.assessments[0].status,"Safe")
        self.assertEqual(result.assessments[0].score,100)
        stats=SafetyAnalytics(); stats.update(result)
        self.assertEqual(stats.compliance_rate(),1)
        self.assertEqual(stats.summary()["assessment_coverage"],1)

    def test_low_confidence_and_cropped_worker(self):
        crop=Detection("person",.95,(100,0,200,300))
        pipe=SafetyPipeline(FakeDetector(["person","helmet","vest","machinery"],[crop,VEST]))
        self.assertIsNone(pipe.process_frame(FRAME,"cam",1).assessments[0].has_helmet)
        weak=Detection("helmet",.45,HELMET.bbox)
        pipe.detector.detections=[PERSON,weak,VEST]
        self.assertIsNone(pipe.process_frame(FRAME,"cam",2).assessments[0].has_helmet)

    def test_helmet_cannot_be_shared_or_assigned_to_feet(self):
        other=Detection("person",.9,(105,60,205,300))
        self.assertEqual(len(assign_ppe([PERSON,other],[HELMET],"helmet")),1)
        feet=Detection("helmet",.95,(125,250,172,290))
        self.assertEqual(assign_ppe([PERSON],[feet],"helmet"),{})

    def test_incident_dedup_and_track_count(self):
        detector=FakeDetector(["person","helmet","vest","machinery"],[PERSON,VEST])
        pipe=SafetyPipeline(detector); stats=SafetyAnalytics()
        first=pipe.process_frame(FRAME,"cam",1); stats.update(first)
        second=pipe.process_frame(FRAME,"cam",2); stats.update(second)
        self.assertEqual(first.assessments[0].person_id,second.assessments[0].person_id)
        self.assertEqual(len(first.violations),1); self.assertEqual(len(second.violations),0)
        detector.detections=[]
        stats.update(pipe.process_frame(FRAME,"cam",3))
        detector.detections=[PERSON,VEST]
        self.assertFalse(pipe.process_frame(FRAME,"cam",4).violations)
        detector.detections=[PERSON,HELMET,VEST]
        pipe.process_frame(FRAME,"cam",5)
        detector.detections=[PERSON,VEST]
        self.assertEqual(len(pipe.process_frame(FRAME,"cam",6).violations),1)
        summary=stats.summary()
        self.assertEqual(summary["total_workers_detected"],1)
        self.assertEqual(summary["total_violations"],1)
        self.assertEqual(summary["no_worker_frames"],1)

    def test_warning_and_unknown_coverage_not_false_safe(self):
        pipe=SafetyPipeline(FakeDetector(["person","vest"],[PERSON]))
        result=pipe.process_frame(FRAME,"cam",1)
        stats=SafetyAnalytics(); stats.update(result)
        self.assertEqual(stats.summary()["session_verdict"],"Warning")
        self.assertEqual(stats.summary()["assessment_coverage"],0)
        self.assertEqual(stats.compliance_rate(),0)

    def test_independent_hazards_logged(self):
        pipe=SafetyPipeline(FakeDetector(["person","helmet","vest","machinery"],[PERSON,MACHINE]))
        r=pipe.process_frame(FRAME,"cam",1)
        self.assertEqual(r.assessments[0].risk_level,RiskLevel.DANGER)
        self.assertEqual(len(r.violations),3)

    def test_separate_cameras(self):
        pipe=SafetyPipeline(FakeDetector(["person"],[PERSON]))
        a=pipe.process_frame(FRAME,"a",1).assessments[0]
        b=pipe.process_frame(FRAME,"b",1).assessments[0]
        self.assertNotEqual(a.person_id,b.person_id)

class StorageTests(unittest.TestCase):
    def test_sqlite_transactions_scope_and_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=Database(local_path=Path(tmp)/"safety.sqlite3")
            db.initialize(); db.initialize()
            run=MonitorRun(SafetyPipeline(FakeDetector(["person","helmet","vest","machinery"],[PERSON,MACHINE])),
                           "test","model.pt")
            run.process(FRAME,"camera")
            session=run.finish()
            db.save_session("workspace-a",session,run.events)
            db.save_session("workspace-a",session,run.events)
            self.assertEqual(len(db.sessions("workspace-a")),1)
            self.assertEqual(len(db.events("workspace-a",session["session_id"])),3)
            self.assertEqual(db.sessions("workspace-b"),[])
            self.assertEqual(db.events("workspace-b",session["session_id"]),[])
            with self.assertRaises(StorageError): db.save_session("workspace-b",session,run.events)
            self.assertIsNone(run.process(FRAME,"camera"))
            db2=Database(local_path=Path(tmp)/"safety.sqlite3")
            self.assertEqual(db2.sessions("workspace-a")[0]["summary"]["total_violations"],3)

    def test_failed_event_transaction_rolls_back_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=Database(local_path=Path(tmp)/"test.sqlite3"); db.initialize()
            run=MonitorRun(SafetyPipeline(FakeDetector(["person","helmet"],[PERSON])),"test","model.pt")
            run.process(FRAME,"camera")
            invalid=run.events[0]
            invalid.score=150
            with self.assertRaises(StorageError): db.save_session("ws",run.finish(),[invalid])
            self.assertEqual(db.sessions("ws"),[])

    def test_tls_validation(self):
        with self.assertRaises(StorageError): Database("postgresql://user:secret@host/db?sslmode=disable")
        db=Database("postgresql://user:secret@host/db?sslmode=require")
        self.assertEqual(db.channel_binding,"require")

if __name__=="__main__":
    unittest.main()
