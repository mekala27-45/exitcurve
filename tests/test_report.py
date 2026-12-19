import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class Planner(unittest.TestCase):
    def test_only_simulation_exposes_assets(self):
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            for imported in (False, True):
                args = [sys.executable, "-m", "exitcurve", "--out", root,
                        "--assets", "500", "--draws", "20"]
                if imported:
                    args.extend(["--csv", str(work / "observed.csv")])
                subprocess.run(args, check=True, capture_output=True)
                page = (work / "exitcurve.html").read_text(encoding="utf-8")
                data, _ = json.JSONDecoder().raw_decode(page.split("const d=", 1)[1])
                self.assertNotIn("fleet", json.loads((work / "metrics.json").read_text()))
                self.assertEqual(len(data["fleet"]), 0 if imported else 150)
                if not imported:
                    self.assertTrue(all(len(i["risk"]) == 12 for i in data["fleet"]))
                else:
                    self.assertNotIn("a000007", page)
