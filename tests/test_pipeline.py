import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS, SAMPLE = os.path.join(ROOT, "data", "runs"), os.path.join(ROOT, "data", "raw_sample")


class ExtractionTests(unittest.TestCase):
    def test_raw_sample_gives_the_stored_rows(self):
        for campaign in sorted(os.listdir(SAMPLE)):
            with self.subTest(campaign=campaign), tempfile.TemporaryDirectory() as out:
                subprocess.run([sys.executable, os.path.join(ROOT, "pipeline", "extract_runs.py"), os.path.join(SAMPLE, campaign), "--campaign", campaign,
                                "--out", out, "--jobs", "1"], check=True, capture_output=True)
                new = pd.read_csv(os.path.join(out, campaign + "_runs.csv.gz"), dtype={"mechanism": str})
                old = pd.read_csv(os.path.join(RUNS, campaign + "_runs.csv.gz"), dtype={"mechanism": str})
                key = ["sfc", "policy", "mechanism", "rho", "run"]
                rows = old.reset_index().merge(new[key], on=key)
                self.assertEqual(len(rows), 10)
                pd.testing.assert_frame_equal(rows[new.columns], new)
                for kind, fields in (("delays", ["counts"]), ("vnfs", ["occupancy", "client", "delegated_in", "delegated_out"])):
                    a, b = (np.load(os.path.join(d, "%s_%s.npz" % (campaign, kind))) for d in (out, RUNS))
                    for f in fields:
                        stored = b[f]
                        np.testing.assert_array_equal(a[f], np.concatenate([stored[b["first"][i]:b["first"][i + 1]] for i in rows["index"]]))


if __name__ == "__main__":
    unittest.main()
