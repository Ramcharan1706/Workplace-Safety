"""Opt-in integration smoke test. Set WPS_TEST_DATABASE_URL to a disposable Neon DB."""
import os
import unittest
from uuid import uuid4
from datetime import datetime,timezone
from storage.database import Database
from core.schemas import ViolationEvent,RiskLevel

@unittest.skipUnless(os.getenv("WPS_TEST_DATABASE_URL"),"Requires disposable Neon test database")
class NeonIntegrationTest(unittest.TestCase):
    def test_transaction_and_history(self):
        db=Database(os.environ["WPS_TEST_DATABASE_URL"])
        db.initialize()
        now=datetime.now(timezone.utc)
        sid,ws=str(uuid4()),str(uuid4())
        session=dict(session_id=sid,source_mode="integration-test",model_name="fake.pt",
                     started_at=now.isoformat(),ended_at=now.isoformat(),summary={"total_violations":1,"compliance_rate":None})
        event=ViolationEvent(now,"cam","p1",RiskLevel.DANGER,"Unsafe","R2_NO_HELMET","Test event",None,.9)
        try:
            db.save_session(ws,session,[event])
            db.save_session(ws,session,[event])
            self.assertEqual(db.sessions(ws)[0]["summary"]["total_violations"],1)
            self.assertEqual(len(db.events(ws,sid)),1)
            self.assertEqual(db.events("unrelated",sid),[])
        finally:
            with db.connect() as conn:
                db.query(conn,"DELETE FROM wps_monitoring_sessions WHERE session_id=? AND workspace_id=?",(sid,ws))
