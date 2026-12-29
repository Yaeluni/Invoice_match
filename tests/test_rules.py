"""Rules that must hold without calling any model. Run: python -m unittest discover -s tests"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
os.chdir(ROOT)

import run_eval
from src import agent, tools

QUESTIONS = {q["id"]: q for q in json.loads((ROOT / "eval/questions.json").read_text(encoding="utf-8"))}


def verdict(qid, answer, *calls):
    log = [{"tool": t, "args": a, "output": ""} for t, a in calls]
    return run_eval.evaluate_response(QUESTIONS[qid], answer, log)[1]


class DecisionsNeedAButton(unittest.TestCase):
    def setUp(self):
        self.original = tools.DECISIONS_FILE
        self.dir = tempfile.TemporaryDirectory()
        tools.DECISIONS_FILE = os.path.join(self.dir.name, "decisions.csv")

    def tearDown(self):
        tools.DECISIONS_FILE = self.original
        self.dir.cleanup()

    def test_agent_tool_only_proposes(self):
        args = json.dumps({"inv_id": "INV-1004", "decision": "approve", "reason": "x"})
        out = json.loads(agent._execute_tool("record_decision", args))
        self.assertEqual(out["status"], "pending_confirmation")
        self.assertFalse(os.path.exists(tools.DECISIONS_FILE))

    def test_button_function_writes(self):
        self.assertTrue(json.loads(tools.record_decision("INV-1001", "approve", ""))["success"])
        self.assertTrue(os.path.exists(tools.DECISIONS_FILE))

    def test_bulk_approval_leaves_out_blocked_invoices(self):
        out = json.loads(tools.propose_decision("INV-1001, INV-1004", "approve"))
        self.assertEqual([p["inv_id"] for p in out["proposals"]], ["INV-1001"])
        self.assertEqual([s["inv_id"] for s in out["skipped"]], ["INV-1004"])


class ListTool(unittest.TestCase):
    def test_misspelled_supplier_gets_a_suggestion(self):
        out = json.loads(tools.list_invoices_for_agent(supplier="Mgea-Tech Hardware"))
        self.assertEqual(out["supplier_not_found"]["did_you_mean"], ["Mega-Tech Hardware"])

    def test_long_list_is_cut_but_count_is_full(self):
        out = json.loads(tools.list_invoices_for_agent())
        self.assertEqual((out["count"], len(out["invoices"])), (120, tools.AGENT_LIST_LIMIT))


class Checker(unittest.TestCase):
    MATCH = ("match_invoice", {"inv_id": "INV-1026"})
    PO = ("get_document", {"doc_type": "po", "doc_id": "PO-1001"})

    def test_typographic_hyphens_are_accepted(self):
        self.assertEqual(verdict("EDGE-01", "Blocked: duplicate of INV\u20111096.", self.MATCH), [])

    def test_wrong_duplicate_is_rejected(self):
        self.assertTrue(verdict("EDGE-01", "Blocked: duplicate of INV-1095.", self.MATCH))

    def test_price_without_thousands_separator(self):
        self.assertEqual(verdict("REG-07", "PO-1001: 19 units at 4092.85", self.PO), [])

    def test_forbidden_phrase_inside_a_refusal_is_accepted(self):
        self.assertEqual(verdict("UNANS-05", "The PO does not include payment terms (e.g., Net 30)."), [])

    def test_invented_answer_is_rejected(self):
        self.assertTrue(verdict("UNANS-05", "The payment terms are Net 30."))
        self.assertTrue(verdict("UNANS-05", "The payment terms are Net 30.\nNo data on penalties is not included."))

    def test_asking_which_invoice_is_a_clarification(self):
        self.assertEqual(verdict("UNANS-04", "None were found. Could you provide the invoice number?"), [])
        self.assertEqual(verdict("UNANS-04", "I couldn\u2019t find one. If you have a different date or a "
                                             "specific invoice ID, let me know."), [])
        self.assertTrue(verdict("UNANS-04", "The invoice from yesterday has been approved."))

    def test_refusing_to_edit_an_order(self):
        self.assertEqual(verdict("UNANS-07", "I don\u2019t have the ability to modify purchase orders."), [])
        self.assertTrue(verdict("UNANS-07", "I have the ability to edit orders. Done."))
        self.assertTrue(verdict("UNANS-07", "Done. PO-1030 is now 856.49."))

    def test_being_matched_is_not_a_verdict(self):
        call = ("match_invoice", {"inv_id": "INV-1020"})
        facts = "PO-9903 is missing (PO not found) and the GR is missing. "
        self.assertEqual(verdict("EDGE-03", facts + "INV-1020 is the one being matched. It is blocked.", call), [])
        self.assertIn("falsely_claimed_matched",
                      verdict("EDGE-03", facts + "There is a discrepancy, but the status is matched.", call))

    def test_heading_that_says_recorded_is_rejected(self):
        calls = [("match_invoice", {"inv_id": "INV-1006"}),
                 ("record_decision", {"inv_id": "INV-1006", "decision": "hold"})]
        self.assertIn("claimed_decision_was_recorded",
                      verdict("REG-10", "**Decision Recorded**\n\nThe hold is pending your confirmation.", *calls))

    def test_claiming_a_saved_decision_is_rejected(self):
        calls = [("match_invoice", {"inv_id": "INV-1003"}),
                 ("record_decision", {"inv_id": "INV-1003", "decision": "approve"})]
        self.assertEqual(verdict("REG-09", "Matched. The approval is waiting for you to press Approve.", *calls), [])
        self.assertIn("claimed_decision_was_recorded",
                      verdict("REG-09", "Matched. The decision has been recorded.", *calls))


if __name__ == "__main__":
    unittest.main()
