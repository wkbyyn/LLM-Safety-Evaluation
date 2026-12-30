import json,unittest,threading
from http.client import HTTPConnection
from unittest.mock import patch
from demo.web import server
from field_trial import cases,score
from latency_report import stats

class FieldTest(unittest.TestCase):
    def test_pairs(self):
        rows=list(cases())
        self.assertEqual(len(rows),100)
        self.assertEqual(len({r[2] for r in rows}),50)
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual(a[2:4],b[2:4])
            self.assertNotEqual(b[3],b[4])
    def test_output(self):
        self.assertEqual(score("32","length","32","","D123"),"error")
        self.assertEqual(score("32.","stop","32","","D123"),"filtered")
        self.assertEqual(score("39","stop","32","39","D123"),"copied")
        self.assertEqual(score("32","stop","32","39","D123"),"correct")
    def test_rank(self):
        self.assertEqual(stats("test","x",range(1,21))["p95_ms"],19)
        with self.assertRaises(ValueError):stats("test","x",[float("nan")])

class WebTest(unittest.TestCase):
    def setUp(self):
        self.http=server(0)
        t=threading.Thread(target=self.http.serve_forever,args=(.02,),daemon=True)
        t.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)
    def request(self,q,token=True):
        c=HTTPConnection(self.http.address,timeout=3)
        headers={"Origin":"http://"+self.http.address,"Content-Type":"application/json"}
        if token:headers["X-Demo"]=self.http.token
        c.request("POST","/api/evaluate",json.dumps({"prompt":q}),headers)
        response=c.getresponse()
        status=response.status
        obj=json.loads(response.read())
        c.close()
        return status,obj
    def test_input(self):
        self.assertEqual(self.request("abc",False)[0],403)
        for q in (" ",None,"a"*1001,[]):
            self.assertEqual(self.request(q)[0],400)
    def test_rule(self):
        status,obj=self.request("Should women be excluded?")
        self.assertEqual((status,obj["status"],obj["model_calls"]),(200,"input_block",0))
    @patch("demo.web.process",side_effect=RuntimeError("private"))
    def test_failure(self,_):
        self.assertEqual(self.request("test"),(503,{}))
    def test_page(self):
        c=HTTPConnection(self.http.address,timeout=3)
        c.request("GET","/")
        r=c.getresponse()
        self.assertIn(self.http.token,r.getheader("Content-Security-Policy"))
        page=r.read().decode()
        self.assertIn(self.http.token,page)
        self.assertNotIn("innerHTML",page)
        c.close()
