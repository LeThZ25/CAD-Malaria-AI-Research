"""Regression checks for language switching without losing the research context."""

from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class BilingualUITest(unittest.TestCase):
    def test_language_switch_preserves_filters_and_selected_image(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        app.selectbox(key="model_choice").set_value("custom_cnn").run()
        app.selectbox(key="split_filter").set_value("test").run()
        app.selectbox(key="category_filter").set_value("Parasitized").run()
        app.button(key="random_sample").click().run()
        selected = app.selectbox(key="selected_sample").value
        self.assertIsNotNone(selected)
        app.selectbox(key="language").set_value("en").run()
        self.assertEqual([tab.label for tab in app.tabs], ["Image analysis", "Evaluation"])
        self.assertEqual(app.selectbox(key="selected_sample").value, selected)
        self.assertEqual(app.selectbox(key="split_filter").value, "test")
        self.assertEqual(app.selectbox(key="category_filter").value, "Parasitized")
        app.selectbox(key="language").set_value("vi").run()
        self.assertEqual(app.selectbox(key="selected_sample").value, selected)
        self.assertEqual(app.selectbox(key="model_choice").value, "custom_cnn")
        app.selectbox(key="model_choice").set_value("both").run()
        app.toggle(key="show_gradcam").set_value(True).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        app.radio(key="image_source").set_value("upload").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)

    def test_svg_assets_are_valid_and_decorative(self):
        assets = list((ROOT / "assets" / "icons").glob("*.svg"))
        self.assertEqual(len(assets), 8)
        for asset in assets:
            svg = ET.parse(asset).getroot()
            self.assertEqual(svg.get("aria-hidden"), "true")
            self.assertIsNotNone(svg.get("viewBox"))


if __name__ == "__main__":
    unittest.main()
