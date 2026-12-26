"""Optional Streamlit smoke test; runs automatically with UI dependencies installed."""
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
import unittest

AVAILABLE = all(find_spec(x) is not None for x in ("streamlit","cv2","pandas"))

@unittest.skipUnless(AVAILABLE,"UI dependencies not installed")
class UISmokeTest(unittest.TestCase):
    def test_app_opens_without_neon_or_model(self):
        from streamlit.testing.v1 import AppTest
        with patch.dict("os.environ",{"DATABASE_URL":"","WPS_ACCESS_CODE":""}):
            app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"main.py"))
            app.run(timeout=30)
            self.assertEqual(len(app.exception),0)
            self.assertEqual([tab.label for tab in app.tabs],["Monitor","Latest report","Saved history"])
