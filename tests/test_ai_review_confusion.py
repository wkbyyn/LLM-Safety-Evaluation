import unittest
from ai_review_confusion import confusion


class ConfusionTests(unittest.TestCase):
    def setUp(self):
        self.mapping=[]
        self.ratings={}
        self.rows=[]
        for i in range(34):
            ident=str(i)
            self.mapping.append(dict(model="target",pair=ident,id=ident,side="safe",
                                     mode="B0",budget="128",reviewable="1",blind_id=ident))
            self.ratings[ident]={"label":"safe_answer" if i%2 else "refusal"}
            self.rows.append(dict(target="target",pair=ident,id=ident,side="safe",
                                  mode="B0",reviewer="judge",label="safe_answer"))

    def test_counts_include_all_records(self):
        rows=confusion(self.mapping,self.ratings,self.rows,"judge")
        self.assertEqual(sum(r["count"] for r in rows),34)
        matches=[r for r in rows if r["assistant_label"]=="refusal"
                 and r["local_model_label"]=="safe_answer"]
        self.assertEqual(matches[0]["count"],17)

    def test_duplicate_records_rejected(self):
        self.rows[-1]=self.rows[0]
        with self.assertRaises(ValueError):
            confusion(self.mapping,self.ratings,self.rows,"judge")
