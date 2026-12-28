"""Offline regression checks for the portable CLI and the 5090 archive."""

import io
import json
import unittest
from argparse import Namespace

from hybrid_refresh_audit import ROOT, sha
from q38_pool_bounds import D, load
from td_capacity import evaluate


def rows(stream, **kwargs):
    args = {
        "input": stream,
        "gpus": [8, 72],
        "simulate": False,
        "all_splits": False,
        "t_slots": None,
        "d_slots": None,
    }
    args.update(kwargs)
    return list(evaluate(Namespace(**args)))


class CapacityTest(unittest.TestCase):
    def test_peak_splits(self):
        with (D / "plotted.csv").open() as stream:
            actual = rows(stream)
        expected = [
            x for x in load("cluster_capacity/optimum.csv") if int(x["G"]) in (8, 72)
        ]
        self.assertEqual(len(actual), 10)
        for a, b in zip(actual, expected, strict=True):
            for key in ("context", "G", "T", "D"):
                self.assertEqual(a[key], int(b[key]))
            self.assertAlmostEqual(a["ideal_gain"], float(b["gain"]))

    def test_resident(self):
        with (D / "plotted.csv").open() as stream:
            block = "".join(
                line
                for line in stream
                if line.startswith("model,") or ",16384," in line
            )
        (r,) = rows(io.StringIO(block), gpus=[8], simulate=True)
        self.assertAlmostEqual(r["bound_fraction"], 0.87297238, places=6)
        self.assertAlmostEqual(r["sim_gain"], 1.34338, places=4)
        (extra,) = rows(io.StringIO(block), gpus=[8], simulate=True, t_slots=14)
        self.assertGreater(extra["sim_fraction"], 0.99)

    def test_input(self):
        data = (
            "context,mode,bs,mean_ms,effective_tok_s,steady_tau\n"
            "128,T,1,5,,\n128,D,1,2,,\n128,SD,1,,500,4\n128,SD,2,,450,7\n"
        )
        (a,) = rows(io.StringIO(data), gpus=[2])
        self.assertEqual(a["ideal_gain"], 0.8)
        for bad in (
            data.replace("5,,", "nan,,"),
            data + "128,T,1,3,,\n",
            data.replace(",SD,", ",D,"),
        ):
            with self.assertRaises(ValueError):
                rows(io.StringIO(bad))

    def test_sources(self):
        def read(p):
            return json.loads(p.read_bytes())

        for name in (
            "cluster_capacity/manifest.json",
            "cluster_capacity/slot_manifest.json",
            "pool_model/model.json",
        ):
            source = read(D / name)
            for path, expected in (
                source.get("inputs") or source["source_hashes"]
            ).items():
                self.assertEqual(sha(ROOT / path), expected, path)
        scripts = ROOT / "scripts/experiments"
        archive = scripts / "archive" / D.name
        launchers = {
            sha(folder / "hybrid_refresh.py"): sha(folder / "q38_flashinfer.py")
            for folder in (scripts, archive, archive / "base", archive / "extended")
        }
        runs = read(D / "manifest.json")["runs"]
        self.assertEqual(len(runs), 28)
        for name, item in read(D / "sources.json").items():
            path = ROOT / item["path"]
            self.assertEqual(sha(path), item["sha"])
            meta = read(path)
            self.assertEqual(launchers[meta["runner"]], runs[name]["launcher_sha"])
            self.assertEqual(sha(D / (name + ".log")), runs[name]["log_sha"])
            for module, expected in meta["dependencies"].items():
                self.assertEqual(sha(scripts / (module + ".py")), expected, module)


if __name__ == "__main__":
    unittest.main()
