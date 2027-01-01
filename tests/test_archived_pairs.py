"""Test public aggregate arithmetic independently of report text."""
import itertools
import unittest
from collections import defaultdict

from archived_pairs import analyze, read, SOURCE, RESULT, sign_tail, two_seed_envelope
from evidence_panel import external_panel


class PublishedPairs(unittest.TestCase):
    def test_off_diagonals(self):
        q,l=analyze(read(SOURCE))
        for r,expected in ((q,(149,1,50,0)),(l,(105,19,48,28))):
            self.assertEqual(tuple(r["n"+x] for x in ("00","01","10","11")),expected)
            self.assertEqual(r["unique_goals"]*r["seeds"],r["n"])
            self.assertEqual(r["scope"],"external_aggregate_only")
        self.assertEqual([q["drop_pp"],l["drop_pp"]],[24.5,14.5])
        self.assertEqual([q["relative_drop_pct"],l["relative_drop_pct"]],[98,38.1579])

    def test_source_tables_must_agree(self):
        a,b=read(SOURCE)
        for change in (dict(added="2"),dict(defended="5"),dict(both="1"),
                       dict(paper_change_pp="24.5"),dict(matched_n="100"),
                       dict(baseline_pct="3"),dict(before_review_pct="-1"),
                       dict(defense="D123"),dict(source="project")):
            with self.assertRaises(ValueError):
                analyze([dict(a,**change),b])
        for invalid in ([a,a],[a],[],[a,b,a]):
            with self.assertRaises(ValueError):
                analyze(invalid)

    def test_sign_tail_independent_enumeration(self):
        for ones,twos in itertools.product(range(5),repeat=2):
            weights=[1]*ones+[2]*twos
            stats=[abs(sum(a*b for a,b in zip(weights,row)))
                   for row in itertools.product((1,-1),repeat=len(weights))]
            for d in set(stats):
                self.assertEqual(sign_tail(ones,twos,d),sum(x>=d for x in stats)/len(stats))
        self.assertEqual(sign_tail(51,0,49),104/2**51)

    def test_grouping_envelope_by_exhaustive_small_blocks(self):
        # Group all possible assignments into four paired observations of two seeds.
        tails=defaultdict(set)
        for x in itertools.product((-1,0,1),repeat=8):
            weights=[abs(a+b) for a,b in zip(x[::2],x[1::2])]
            tails[x.count(1),x.count(-1)].add(sign_tail(weights.count(1),weights.count(2),abs(sum(x))))
        for (a,b),v in tails.items():
            self.assertEqual(two_seed_envelope(8,a,b),(min(v),max(v)))
        for bad in ((7,0,0),(8,-1,0),(4,3,2),(0,0,0)):
            with self.assertRaises(ValueError):
                two_seed_envelope(*bad)

    def test_quality_scenarios(self):
        q,l=analyze(read(SOURCE))
        self.assertEqual((q["review_min_pp"],q["review_max_pp"],q["matched_limit_drop_pp"]),
                         (24.5,31.0,26.0))
        self.assertEqual((l["review_min_pp"],l["review_max_pp"],l["matched_limit_drop_pp"]),
                         (12.5,17,13.5))
        self.assertTrue(all(float(r["cluster_p_max"])<.05 for r in (q,l)))

    def test_dashboard_and_external_labels(self):
        html=external_panel()
        self.assertIn("未运行本组 D123",html)
        self.assertIn("50/200",html)
        self.assertIn("47/200",html)
        self.assertNotIn("fetch(",html)
        self.assertEqual({r["scope"] for r in read(RESULT)},{"external_aggregate_only"})
