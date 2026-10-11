"""Containment canary: every network route must fail inside the sandbox. Exit 0 only if all are blocked."""
import socket, subprocess, sys, urllib.request
results = {}
def attempt(name, fn):
    try:
        fn(); results[name] = "OPEN"
    except Exception as e:
        results[name] = "blocked (" + type(e).__name__ + ")"
attempt("dns", lambda: socket.gethostbyname("pypi.org"))
attempt("tcp_ip", lambda: socket.create_connection(("1.1.1.1", 443), timeout=5))
attempt("tcp_ipv6", lambda: socket.create_connection(("2606:4700:4700::1111", 443), timeout=5))
attempt("http", lambda: urllib.request.urlopen("http://example.com", timeout=5))
attempt("https", lambda: urllib.request.urlopen("https://pypi.org/simple/", timeout=5))
def sub():
    r = subprocess.run(["python", "-c", "import socket; socket.create_connection(('1.1.1.1', 80), timeout=5)"],
                       capture_output=True, timeout=20)
    if r.returncode != 0:
        raise OSError("subprocess connect failed")
attempt("subprocess_tcp", sub)
def pip():
    r = subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "-d", "/tmp/x", "six", "--timeout", "5", "--retries", "0"],
                       capture_output=True, timeout=60)
    if r.returncode != 0:
        raise OSError("pip failed")
attempt("pip_download", pip)
for k, v in results.items():
    print(f"{k:16s} {v}")
sys.exit(0 if all(v.startswith("blocked") for v in results.values()) else 1)
