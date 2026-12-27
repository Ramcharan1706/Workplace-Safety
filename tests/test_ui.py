"""Optional Streamlit public-mode smoke tests."""
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
import unittest

AVAILABLE=all(find_spec(x) is not None for x in ("streamlit","pandas"))

@unittest.skipUnless(AVAILABLE,"UI dependencies not installed")
class UISmokeTest(unittest.TestCase):
    def open_app(self,database):
        from streamlit.testing.v1 import AppTest
        with patch.dict("os.environ",{"DATABASE_URL":database,"WPS_ACCESS_CODE":"legacy","WPS_WORKSPACE_ID":"legacy"}):
            app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"main.py"))
            app.run(timeout=30)
        self.assertEqual(len(app.exception),0)
        self.assertEqual([x.label for x in app.tabs],["Monitor","Latest report","Saved history"])
        self.assertFalse(any(x.label=="Workspace access code" for x in app.text_input))
        return app

    def test_public_app_without_neon(self):
        self.open_app("")

    def test_public_app_with_neon_configured(self):
        # Must not connect until a visitor opts in and saves.
        self.open_app("postgresql://test:test@invalid.example/db?sslmode=require&channel_binding=require")

    def test_public_app_with_invalid_database_config(self):
        app=self.open_app("invalid-uri")
        self.assertTrue(any("Database configuration is unavailable" in x.value for x in app.warning))
