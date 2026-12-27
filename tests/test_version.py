"""描き方のコードが変わったのに、VERSION を上げ忘れていないか。
VERSION は、前にできている絵を作り直すかどうかを決める番号で、上げ忘れると、古い描き方の絵が混ざったまま残る。

この試験が落ちたら：できる絵が変わる直しなら、draw/enlargefolder.py の VERSION を 1 つ上げる。変わらない直しなら、そのまま。
どちらの時も、下の KNOWN を、落ちた時に出る値に書き直す。"""
import ast
import hashlib
import io
import tokenize
from pathlib import Path

import zrebytescale
from zrebytescale.draw.enlargefolder import VERSION

KNOWN = (11, "92796b1c3373bc8e")
OTHERS = {"__init__.py", "__main__.py", "camera.py", "camrun.py", "cli.py", "crop.py", "moon.py", "moonrun.py", "proof.py", "retype.py", "sample.py", "seeing.py", "sky.py", "skyfile.py", "skyrun.py", "ui.py"}          # folder・stack の絵には関わらない


def bare(text: str) -> str:
    """コードから、注釈と説明の文と空きを除いた物（どの版の Python でも同じになる）"""
    rows = text.splitlines(keepends=True)
    said = [n.body[0] for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str)]
    notes = [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]
    for t in notes:
        rows[t.start[0] - 1] = rows[t.start[0] - 1][:t.start[1]] + "\n"
    for n in said:
        for i in range(n.lineno - 1, n.end_lineno):
            rows[i] = "\n"
    return "\n".join(r.rstrip() for r in rows if r.strip())


def test_bare_leaves_only_what_runs():
    a = '"""説明"""\nX = 1   # 注\n\ndef f():\n    """説明\n    2 行目"""\n    return "#ではない"\n'
    assert bare(a) == 'X = 1\ndef f():\n    return "#ではない"'
    assert bare(a) == bare(a.replace("注", "別の注").replace("2 行目", "")) != bare(a.replace("1", "2"))


def test_version_goes_up_when_the_drawing_changes():
    root = Path(zrebytescale.__file__).parent
    files = sorted(f for f in [*root.glob("*.py"), *(root / "draw").glob("*.py")] if f.name not in OTHERS)
    now = hashlib.sha256("\n".join(f.name + "\n" + bare(f.read_text(encoding="utf-8")) for f in files).encode()).hexdigest()[:16]
    assert (VERSION, now) == KNOWN, "描き方のコードが変わっています（この試験の初めの説明を読んでください）"
