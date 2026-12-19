"""Unit tests for scripts/roadmap_sync.py (run: python3 -m unittest discover -s tests/tools)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import roadmap_sync as rs  # noqa: E402

ROADMAP = """# AIOS roadmap

- [ ] M9.9 not in a milestone section, ignored

## M1. Governance core

- [x] M1.1 Done item
- [ ] M1.5 Parent
  - [x] M1.5a First child
  - [ ] M1.5b Second child
    - [ ] M1.5b1 Grandchild
- [x] M1.10 Another (v0.1)

## M7. System services

- [ ] M7.1 Core item
- [x] M7.2 Kernel item
  - [x] M7.2a Kernel child
"""


class ParseTest(unittest.TestCase):
    def setUp(self):
        self.ms = rs.parse(ROADMAP)

    def test_sections_and_top_level_items(self):
        self.assertEqual([m.title for m in self.ms], ["M1. Governance core", "M7. System services"])
        self.assertEqual([i.id for i in self.ms[0].items], ["M1.1", "M1.5", "M1.10"])
        self.assertEqual([i.done for i in self.ms[0].items], [True, False, True])

    def test_nesting(self):
        parent = self.ms[0].items[1]
        self.assertEqual(parent.ids(), ["M1.5", "M1.5a", "M1.5b", "M1.5b1"])
        self.assertEqual(rs.checklist(parent.children)[2], "  - [ ] **M1.5b1** Grandchild")

    def test_workstreams_and_labels(self):
        self.assertEqual(rs.workstream("M7.1"), "core")
        self.assertEqual(rs.workstream("M7.2a"), "kernel")
        self.assertEqual(rs.workstream("M7.20"), "core")
        self.assertEqual(rs.workstream("M2.3b"), "services")
        self.assertIn("v0.1", rs.labels_for(self.ms[0].items[2]))

    def test_pull_requests_go_to_their_top_level_item(self):
        log = [
            "M1.5b1: grandchild (#7)",
            "M1.5c: not in roadmap but extends M1.5 (#8)",
            "M1.10: another (#9)",
            "M1.1: done (#3)",
            "Merge branch main",
            "M1.11: unknown, never M1.1 (#10)",
        ]
        self.assertEqual(rs.pull_requests(log, self.ms), {"M1.5": [7, 8], "M1.10": [9], "M1.1": [3]})

    def test_body_has_marker_subitems_and_prs(self):
        body = rs.issue_body(self.ms[0].items[1], "o/r", [7, 8])
        self.assertTrue(body.startswith("<!-- roadmap-item: M1.5 -->"))
        self.assertIn("- [x] **M1.5a** First child", body)
        self.assertIn("#7, #8", body)

    def test_long_titles_are_cut(self):
        item = rs.Item("M1.1", "x" * 200, False)
        self.assertEqual(len(rs.issue_title(item)), 120)


if __name__ == "__main__":
    unittest.main()
