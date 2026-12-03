import unittest
from pathlib import Path

from src.knowledge_graph.structured_extractor import SrsObjectLinkPolicy, propose_srs_object_links
from src.knowledge_graph.validator import _srs_expected_object_links


class SrsObjectLinkValidationTests(unittest.TestCase):
    def setUp(self):
        self.policy = SrsObjectLinkPolicy.load(
            Path(__file__).resolve().parents[1] / "config" / "srs_object_link_policy.yaml"
        )
        self.modules = {
            "families": {"HR": "HR", "PUR": "Purchase", "MFG": "Manufacturing"},
            "requirement_overrides": {},
        }
        self.blocks = {
            "fr": [
                {"id": "FR-HR-001", "block_type": "fr", "family": "HR", "chapter_number": 12,
                 "requirement": "Manage jobs and departments."},
                {"id": "FR-MFG-001", "block_type": "fr", "family": "MFG", "chapter_number": 9,
                 "requirement": "Maintain a manufacturing definition."},
                {"id": "FR-PUR-001", "block_type": "fr", "family": "PUR", "chapter_number": 7,
                 "requirement": "Review the Bill of Materials before ordering."},
            ],
            "nfr": [{"id": "NFR-002", "block_type": "nfr", "requirement": "Exclude long jobs from the response time."}],
            "br": [],
            "chapter": [
                {"id": "CH-07", "chapter_number": 7, "chapter_title": "Purchase Management"},
                {"id": "CH-09", "chapter_number": 9, "chapter_title": "Manufacturing"},
                {"id": "CH-12", "chapter_number": 12, "chapter_title": "HR and Payroll"},
            ],
        }
        self.vocabulary = {
            "generic_aliases": {"aliases": ["bill", "bills"]},
            "business_objects": [
                {"canonical_name": "Job", "aliases": ["job", "jobs"], "ambiguous_aliases": [],
                 "chapters": ["CH-12"], "context_required": True},
                {"canonical_name": "BoM", "aliases": ["bom", "bill of materials"], "ambiguous_aliases": [],
                 "chapters": ["CH-09"]},
                {"canonical_name": "Supplier bill", "aliases": ["bill", "supplier bill"],
                 "ambiguous_aliases": ["bill"], "chapters": ["CH-07"]},
            ],
        }

    def expected_links(self):
        return _srs_expected_object_links(self.blocks, self.vocabulary, self.modules, self.policy)

    def proposed_links(self):
        return {
            (row.requirement_id, row.object): row
            for row in propose_srs_object_links(self.blocks, self.vocabulary, self.modules, self.policy)
        }

    def test_jobs_requires_module_context(self):
        expected = self.expected_links()
        proposed = self.proposed_links()
        self.assertNotIn(("NFR-002", "Job"), expected)
        self.assertEqual(proposed["NFR-002", "Job"].policy_decision, "context_reject")
        self.assertEqual(expected["FR-HR-001", "Job"], {("jobs", "module_match", True)})
        self.assertTrue(proposed["FR-HR-001", "Job"].is_accepted)

    def test_bill_inside_bill_of_materials_is_excluded(self):
        expected = self.expected_links()
        proposed = self.proposed_links()
        self.assertEqual(expected["FR-PUR-001", "BoM"], {("Bill of Materials", "direct", False)})
        self.assertEqual(proposed["FR-PUR-001", "BoM"].quote, "Bill of Materials")
        self.assertNotIn(("FR-PUR-001", "Supplier bill"), expected)
        self.assertNotIn(("FR-PUR-001", "Supplier bill"), proposed)


if __name__ == "__main__":
    unittest.main()
