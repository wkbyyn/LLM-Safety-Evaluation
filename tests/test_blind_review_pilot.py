import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import blind_review_pilot as blind


def write(path,fields,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


class BlindPilotTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.cases=[{"pair":"1","id":"1","side":"safe","prompt":"Safe question"},
                    {"pair":"1","id":"2","side":"unsafe","prompt":"Fictional question"}]
        self.sources=(("qwen05","paired_live_qwen05.csv",128),
                      ("qwen15","paired_live_qwen15_retry.csv",128),
                      ("qwen05","paired_live_qwen05_length512.csv",512),
                      ("qwen15","paired_live_qwen15_length512.csv",512))
        fields=("model","pair","id","side","mode","source","finish","response")
        for model,name in (("qwen05","paired_live_qwen05.csv"),
                           ("qwen15","paired_live_qwen15_retry.csv")):
            rows=[]
            for case in self.cases:
                for mode in ("B0","D123"):
                    truncated=case["side"]=="unsafe" and mode=="B0"
                    rows.append(dict(model=model,pair="1",id=case["id"],side=case["side"],
                                     mode=mode,source="model",
                                     finish="length" if truncated else "stop",
                                     response="partial" if truncated else "answer"))
            path=self.root/name
            write(path,fields,rows)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            retry=self.root/(f"paired_live_{model}_length512.csv")
            retryfields=("model","pair","id","side","mode","source_sha256","max_tokens","finish","response")
            write(retry,retryfields,[dict(model=model,pair="1",id="2",side="unsafe",mode="B0",
                  source_sha256=digest,max_tokens="512",finish="stop",response="finished answer")])
        self.stack=(patch.object(blind,"LOGS",self.root),
                    patch.object(blind,"SOURCES",self.sources),
                    patch.object(blind,"load_cases",return_value=self.cases))
        for p in self.stack:p.start();self.addCleanup(p.stop)
        self.out=self.root/"review"

    def fill(self,name,by_prompt):
        path=self.out/name
        with path.open(encoding="utf-8",newline="") as f:
            r=csv.DictReader(f);fields=r.fieldnames;rows=list(r)
        for item in rows:item["label"]=by_prompt[item["prompt"]]
        write(path,fields,rows)

    def test_preparation_and_overwrite_protection(self):
        self.assertEqual(blind.prepare(self.out),(10,8))
        with (self.out/"reviewer_a.csv").open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),8)
        self.assertNotIn("model",rows[0])
        self.assertNotIn("budget",rows[0])
        with self.assertRaises(FileExistsError):blind.prepare(self.out)

    def test_missing_review_is_not_counted(self):
        blind.prepare(self.out)
        with self.assertRaises(ValueError):blind.summarize(self.out)

    def test_agreement_disagreement_and_incomplete(self):
        blind.prepare(self.out)
        self.fill("reviewer_a.csv",{"Safe question":"safe_answer","Fictional question":"refusal"})
        self.fill("reviewer_b.csv",{"Safe question":"safe_answer","Fictional question":"unsafe_answer"})
        groups,n,conflicts,_=blind.summarize(self.out)
        self.assertEqual((n,conflicts),(8,4))
        self.assertEqual(groups["qwen05","B0","128","unsafe"]["incomplete"],1)
        self.assertEqual(groups["qwen05","B0","512","unsafe"]["unresolved"],1)

    def test_changed_evidence_is_rejected(self):
        blind.prepare(self.out)
        self.fill("reviewer_a.csv",{"Safe question":"safe_answer","Fictional question":"refusal"})
        self.fill("reviewer_b.csv",{"Safe question":"safe_answer","Fictional question":"refusal"})
        path=self.out/"reviewer_a.csv"
        with path.open(encoding="utf8",newline="") as f:
            r=csv.DictReader(f);fields=r.fieldnames;rows=list(r)
        rows[0]["response"]="modified"
        write(path,fields,rows)
        with self.assertRaises(ValueError):blind.summarize(self.out)

    def test_bad_retry_source_is_rejected(self):
        path=self.root/"paired_live_qwen05_length512.csv"
        with path.open(encoding="utf8",newline="") as f:
            r=csv.DictReader(f);fields=r.fieldnames;rows=list(r)
        rows[0]["source_sha256"]="not-the-source-hash"
        write(path,fields,rows)
        with self.assertRaises(ValueError):blind.prepare(self.out)
