from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock
from importlib.util import find_spec
import io
import unittest
import numpy as np

from core.detector import ConfiguredDetector
from core.pipeline import SafetyPipeline
from core.public_limits import validate_uploads, MAX_VIDEO_BYTES, MAX_IMAGE_BYTES
from core.session import MonitorRun
from core.schemas import Detection
from storage.database import Database
from storage.visitor import visitor_scope

class FakeDetector:
    def available_classes(self): return ["person","helmet","vest","machinery"]
    def detect(self,frame): return [Detection("person",.95,(100,60,200,300))]

class PublicModeTests(unittest.TestCase):
    def test_visitor_scope_stable_and_isolated(self):
        old={"authenticated":True,"private_workspace":"workplace-safety","latest":"old","history":[1],"pending":"old"}
        a,b=visitor_scope(old),visitor_scope({})
        self.assertNotEqual(a,b)
        self.assertEqual(a,visitor_scope(old))
        self.assertTrue(a.startswith("visitor:"))
        self.assertNotIn("history",old)
        self.assertNotIn("latest",old)
        self.assertNotIn("private_workspace",old)

    def test_existing_shared_rows_and_other_visitors_are_private(self):
        with TemporaryDirectory() as tmp:
            db=Database(local_path=Path(tmp)/"test.sqlite3"); db.initialize()
            scope1,scope2=visitor_scope({}),visitor_scope({})
            run=MonitorRun(SafetyPipeline(FakeDetector()),"test","model.pt")
            run.process(np.zeros((480,640,3),dtype=np.uint8),"cam")
            session=run.finish()
            db.save_session("workplace-safety",session,run.events)
            self.assertEqual(db.sessions(scope1),[])
            self.assertEqual(db.events(scope2,session["session_id"]),[])
            run2=MonitorRun(SafetyPipeline(FakeDetector()),"test","model.pt")
            run2.process(np.zeros((480,640,3),dtype=np.uint8),"cam")
            s2=run2.finish()
            db.save_session(scope1,s2,run2.events)
            self.assertEqual(len(db.sessions(scope1)),1)
            self.assertEqual(db.sessions(scope2),[])
            self.assertEqual(db.events(scope2,s2["session_id"]),[])
            self.assertEqual(len(db.sessions("workplace-safety")),1)

    def test_upload_limits(self):
        def item(size): return SimpleNamespace(size=size)
        self.assertIsNone(validate_uploads([item(MAX_VIDEO_BYTES)],"video"))
        self.assertIsNotNone(validate_uploads([item(MAX_VIDEO_BYTES+1)],"video"))
        self.assertIsNotNone(validate_uploads([item(MAX_VIDEO_BYTES)]*3,"video"))
        self.assertIsNotNone(validate_uploads([item(1)]*4,"video"))
        self.assertIsNotNone(validate_uploads([item(0)],"image"))
        self.assertIsNotNone(validate_uploads([item(MAX_IMAGE_BYTES+1)],"image"))
        self.assertIsNotNone(validate_uploads([item(1)]*13,"image"))

    @unittest.skipUnless(find_spec("PIL"),"Pillow not installed")
    def test_image_decode_respects_limits(self):
        from PIL import Image
        from core.public_limits import decode_image
        out=io.BytesIO()
        Image.new("RGB",(1000,500),(255,0,0)).save(out,format="PNG")
        frame=decode_image(out.getvalue())
        self.assertEqual(frame.shape,(480,960,3))
        self.assertEqual(tuple(frame[0,0]),(0,0,255))
        with self.assertRaises(Exception): decode_image(b"not an image")

    def test_frame_limit_preserves_processed_results(self):
        run=MonitorRun(SafetyPipeline(FakeDetector()),"test","model.pt",max_frames=2)
        frame=np.zeros((480,640,3),dtype=np.uint8)
        self.assertIsNotNone(run.process(frame,"cam"))
        self.assertIsNotNone(run.process(frame,"cam"))
        self.assertIsNone(run.process(frame,"cam"))
        self.assertEqual(run.snapshot()["frames_processed"],2)
        self.assertEqual(run.snapshot()["stop_reason"],"Frame limit reached")

    def test_shared_model_keeps_per_session_thresholds(self):
        model=Mock()
        frame=object()
        a=ConfiguredDetector(model,.35,.45)
        b=ConfiguredDetector(model,.7,.2)
        a.detect(frame)
        model.detect.assert_called_once_with(frame,confidence=.35,iou=.45)
        b.detect(frame)
        model.detect.assert_called_with(frame,confidence=.7,iou=.2)
