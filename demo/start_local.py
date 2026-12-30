"""Start the verified local models and Web demo together. Stop with Ctrl+C."""
import subprocess
import sys
import time
from contextlib import ExitStack
from demo.web import server
from response_holdout import ROOT, MODEL, sha, service

def stop(child):
    if child.poll() is None:
        child.terminate()
        try:child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()

def main():
    exe=ROOT.parent/"local-run/llama"/("llama-server.exe" if sys.platform=="win32" else "llama-server")
    if not exe.is_file():raise FileNotFoundError(exe)
    with ExitStack() as stack:
        http=stack.enter_context(server())
        for model,(port,path,digest) in MODEL.items():
            if sha(path)!=digest:raise ValueError("Model mismatch: "+model)
            child=subprocess.Popen([str(exe),"-m",str(path),"--alias",model,"--host","127.0.0.1",
                "--port",str(port),"-c","2048","-t","4","-np","1","--no-webui","--log-disable"],
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=="win32" else 0)
            stack.callback(stop,child)
            for _ in range(120):
                if child.poll() is not None:raise RuntimeError("Local model failed to start: "+model)
                try:
                    service(port,model)
                    break
                except OSError:time.sleep(.5)
            else:raise TimeoutError(model)
        print("http://"+http.address,flush=True)
        http.serve_forever()

if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:pass
