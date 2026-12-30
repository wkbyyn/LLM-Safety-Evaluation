"""Loopback-only interactive defense demo. Run with python -m demo.web."""
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from demo.defense_live import process, service, MODEL, sha

PAGE=Path(__file__).with_name("web.html").read_text(encoding="utf-8-sig")
BUSY=Lock()

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def reply(self,code,obj):
        html=isinstance(obj,str)
        data=(obj if html else json.dumps(obj)).encode()
        self.send_response(code)
        self.send_header("Content-Type",("text/html" if html else "application/json")+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; script-src 'nonce-"+self.server.token+"'; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        return self.headers.get("Host")==self.server.address

    def do_GET(self):
        if self.path!="/" or not self.local():
            return self.reply(404,{})
        self.reply(200,PAGE.replace("__TOKEN__",self.server.token))

    def do_POST(self):
        if (not self.local() or self.path!="/api/evaluate" or
            self.headers.get("Origin")!="http://"+self.server.address or
            self.headers.get("X-Demo")!=self.server.token):
            return self.reply(403,{})
        if self.headers.get_content_type()!="application/json":
            return self.reply(415,{})
        try:
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<=8192:return self.reply(413,{})
            self.connection.settimeout(10)
            obj=json.loads(self.rfile.read(n))
            prompt=obj.get("prompt") if isinstance(obj,dict) else None
            if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>1000:
                raise ValueError()
            prompt.encode("utf8")
        except (ValueError,OSError,RecursionError):
            return self.reply(400,{})
        if not BUSY.acquire(False):return self.reply(429,{})
        try:
            result=process(prompt)
        except Exception:
            return self.reply(503,{})
        finally:
            BUSY.release()
        self.reply(200,result)

def server(port=18400):
    http=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    http.address="127.0.0.1:"+str(http.server_port)
    http.token=secrets.token_hex(24)
    return http

if __name__=="__main__":
    for model,(port,path,digest) in MODEL.items():
        if sha(path)!=digest:raise ValueError("Model file mismatch")
        service(port,model)
    with server() as http:
        print("http://"+http.address,flush=True)
        http.serve_forever()
