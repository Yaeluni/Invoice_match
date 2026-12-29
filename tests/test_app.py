"""Tests of the app screen. They run app.py without a browser and make no API requests."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


class SearchBox(unittest.TestCase):
    def search(self, text, status="all"):
        app = AppTest.from_file(APP, default_timeout=30).run()
        app.sidebar.text_input(key="f_search").set_value(text)
        app.sidebar.selectbox(key="f_status").set_value(status)
        app.run()
        self.assertFalse(app.exception)
        return app

    def test_finds_one_invoice_by_number(self):
        for text in ("INV-1001", "inv 1001", " 1001 "):
            self.assertEqual(self.search(text).session_state["table_ids"], ["INV-1001"], text)

    def test_still_finds_a_supplier(self):
        suppliers = set(self.search("delta").dataframe[0].value["Supplier"])
        self.assertEqual(suppliers, {"Delta Technical Supply"})

    def test_search_and_status_work_together(self):
        # INV-1001 is matched, so it is not among the blocked invoices.
        app = self.search("INV-1001", status="blocked")
        self.assertIn("No invoices match", app.info[0].value)

    def test_reset_clears_the_search(self):
        app = self.search("INV-1001")
        next(b for b in app.sidebar.button if b.label == "Reset Filters").click().run()
        self.assertEqual(app.sidebar.text_input(key="f_search").value, "")
        self.assertGreater(len(app.session_state["table_ids"]), 100)


if __name__ == "__main__":
    unittest.main()
