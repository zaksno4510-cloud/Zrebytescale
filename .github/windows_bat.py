"""Windows の機械で、Zrebytescale.bat をダブルクリックした時と同じ道を通す：準備 → 画面 → 1 枚処理 → 終了 → 2 回目の起動"""
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote

here = Path(sys.argv[1]).resolve()
sys.stdout.reconfigure(encoding="utf-8")


def once(number):
    began = time.monotonic()
    p = subprocess.Popen(["cmd", "/c", str(here / "Zrebytescale.bat")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    said, found = [], []

    def hear():
        for line in p.stdout:
            t = line.decode("utf-8", "replace").rstrip()
            said.append(t)
            print("  |", t, flush=True)
            if m := re.search(r"http://127\.0\.0\.1:\d+/\?k=\S+", t):
                found.append(m[0])
    ear = threading.Thread(target=hear, daemon=True)
    ear.start()
    while not found and p.poll() is None and time.monotonic() - began < 900:
        time.sleep(.2)
    assert found, said[-20:]
    url = found[0]
    base, key = url.split("/?k=")
    print(f"{number} 回目：画面が開くまで {time.monotonic() - began:.0f} 秒", flush=True)

    def ask(path, body=None):
        q = urllib.request.Request(base + path, body, {"X-Key": key})
        return urllib.request.urlopen(q, timeout=60).read()
    assert "Zrebytescale" in urllib.request.urlopen(url, timeout=60).read().decode()
    got = json.loads(ask(f"/api/up?tab=finish&g=g&name={quote('絵 その1.png')}", PICTURE))
    print(got)
    job = json.loads(ask("/api/run", json.dumps({"tab": "finish", "items": got["ids"], "method": "kirei", "scale": "2"}).encode()))["job"]
    until = time.monotonic() + 180
    while time.monotonic() < until:
        now = next(x for x in json.loads(ask("/api/state"))["jobs"] if x["id"] == job)
        if now["state"] not in ("待機中", "処理中"):
            break
        time.sleep(.2)
    print(json.dumps(now, ensure_ascii=False), flush=True)
    assert now["state"] == "完了"
    ask("/api/quit", b"{}")
    print("終了コード", p.wait(60))
    assert p.returncode == 0



sys.path[:0] = [str(here), str(here / "tests")]
from test_ui import drawn, png  # noqa: E402

PICTURE = png(drawn())
once(1)
once(2)
top = here / "zrebytescale" / "__init__.py"                              # 新しい版で上書きした時：部品を入れ直してから開く
top.write_text(re.sub(r'__version__ = ".*?"', '__version__ = "9.9.9"', top.read_text(encoding="utf-8")), encoding="utf-8")
once(3)
have = subprocess.run([str(here / ".venv/Scripts/python.exe"), "-I", "-c", "import importlib.metadata as m; print(m.version('zrebytescale'))"], capture_output=True, text=True).stdout.strip()
print("入れ直した版", have)
assert have == "9.9.9"
print("起動ファイルは、3 回とも動きました")
