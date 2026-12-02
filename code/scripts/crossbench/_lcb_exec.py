"""Safe-ish execution harness for LiveCodeBench stdin problems.

Each generated solution is run as a fresh Python subprocess: the test `input` is fed on
stdin, stdout is captured under a wall-clock timeout, and compared (whitespace-normalized)
to the expected `output`. A solution PASSES a problem iff it passes ALL its test cases.
This is the standard pass@1 semantics for stdin-type competitive-programming tasks.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

CODE_BLOCK = re.compile(r"```(?:python|python3)?\s*\n(.*?)```", re.DOTALL)


def _bytes_to_unicode():
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}  # unicode char -> byte int


_BYTE_DECODER = _bytes_to_unicode()


def _maybe_debyte(text: str) -> str:
    """Some models (e.g. deepseek-coder) emit raw GPT-2 byte-level BPE tokens
    (space=U+0120 'G-dot', newline=U+010A). Decode them back to real bytes."""
    if "Ġ" not in text and "Ċ" not in text:
        return text
    try:
        return bytearray(_BYTE_DECODER[c] for c in text if c in _BYTE_DECODER).decode("utf-8", "replace")
    except Exception:
        return text


def extract_code(completion: str) -> str:
    """Return the last fenced code block (or the raw text if none)."""
    completion = _maybe_debyte(completion or "")
    blocks = CODE_BLOCK.findall(completion)
    if blocks:
        return blocks[-1].strip()
    return completion.strip()


def _norm(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.strip().replace("\r\n", "\n").split("\n")).strip()


def run_one(code: str, stdin: str, timeout: float = 8.0) -> tuple[bool, str]:
    """Run code as a subprocess with stdin; return (ran_without_error, stdout)."""
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "sol.py"
        f.write_text(code)
        try:
            p = subprocess.run([sys.executable, "-I", str(f)], input=stdin,
                               capture_output=True, text=True, timeout=timeout, cwd=td)
            return (p.returncode == 0), p.stdout
        except subprocess.TimeoutExpired:
            return False, ""
        except Exception:
            return False, ""


def passes(code: str, tests: list[dict], timeout: float = 8.0, max_tests: int = 30) -> int:
    """1 if code passes ALL (up to max_tests) test cases, else 0."""
    if not code.strip():
        return 0
    for t in tests[:max_tests]:
        ok, out = run_one(code, t["input"], timeout)
        if not ok or _norm(out) != _norm(t["output"]):
            return 0
    return 1


if __name__ == "__main__":
    # self-test: an echo solution against a test whose output == input
    echo = "import sys\nprint(sys.stdin.read().strip())"
    t = [{"input": "hello\nworld\n", "output": "hello\nworld"}]
    assert passes(echo, t) == 1, "echo should pass"
    add = "a,b=map(int,input().split())\nprint(a+b)"
    assert passes(add, [{"input": "2 3\n", "output": "5"}]) == 1, "add should pass"
    assert passes(add, [{"input": "2 3\n", "output": "6"}]) == 0, "wrong output should fail"
    assert passes("print(1/0)", [{"input": "", "output": "x"}]) == 0, "crash should fail"
    print("executor self-test PASSED")
