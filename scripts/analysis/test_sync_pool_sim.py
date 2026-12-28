import unittest

from sync_pool_sim import simulate, upper


def fixture(n):
    return {
        "model": "fixture",
        "L": 1,
        "Tcap": n,
        "Dcap": n,
        "seq": [[1] * 127],
        "tau": 1,
        "base": 1,
        "T": [0] + [8] * n,
        "D": [0] + [2] * n,
        "d2h": [0] + [1] * n,
        "h2d": [0] + [2] * n,
        "payload": 320 * 1024,
    }


class SimulationTest(unittest.TestCase):
    def run_sim(self, **kw):
        return simulate(fixture(1), 1, 1, warm=100, duration=10000, noise=False, **kw)

    def test_serial_chain(self):
        r = self.run_sim(links="ideal")
        self.assertEqual(r["rounds"], 1000)
        self.assertAlmostEqual(r["util_t"], 0.8)
        self.assertAlmostEqual(r["util_d"], 0.2)
        self.assertAlmostEqual(r["round_ms"], 10)
        self.assertEqual(upper(fixture(1), 1, 1)["upper"], 100)

    def test_kv(self):
        r = self.run_sim(control_us=0)
        # No T->D transfer after the last token.
        self.assertLessEqual(abs(r["rounds"] - 10000 / (10 + 3 * 126 / 127)), 1)
        self.assertAlmostEqual(r["wire"], 3)

    def test_saturation(self):
        for k in ("pack", "stripe", "group"):
            r = simulate(
                fixture(4),
                3,
                1,
                duration=5000,
                noise=False,
                layout=k,
                links="ideal",
                wait_t=1,
                wait_d=0.1,
            )
            self.assertLessEqual(r["rounds"] / 5, upper(fixture(4), 3, 1)["upper"] + 1)
            self.assertLessEqual(r["b_d"], 4)
            self.assertGreater(r["b_d"], 0)

    def test_open(self):
        r = self.run_sim(rate=10, links="25")
        self.assertGreater(r["backlog"], 0)
        self.assertGreater(r["q_in"], 0)
        self.assertLessEqual(r["tps"], 100)

    def test_slot_deadlines(self):
        v = fixture(4)
        r = simulate(
            v,
            2,
            1,
            noise=False,
            warm=500,
            duration=3000,
            trace=True,
            links="25",
            wait_t=2,
            wait_d=1,
            dtcap=1,
        )
        rows = [x for x in r["timeline"] if x["slot0"]]
        self.assertGreater(len(rows), 6)
        for a, b in zip(rows, rows[1:]):
            self.assertNotEqual(a["worker"], b["worker"])
            self.assertGreaterEqual(b["start"], a["end"])


if __name__ == "__main__":
    unittest.main()
