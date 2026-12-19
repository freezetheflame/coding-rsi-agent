"""Unit tests for the 4-tier File-Edit Kernel and pre-write AST syntax gate."""

from __future__ import annotations

from agent_harness.tools.edit_kernel import EditHunk, apply_edits_atomic


def test_exact_match_and_ambiguity_rejection():
    src = "def foo():\n    x = 1\n    return x\n"
    out, final = apply_edits_atomic(
        rel_path="mod.py",
        original_content=src,
        hunks=[EditHunk(old_str="    x = 1", new_str="    x = 2")],
    )
    assert out.ok and out.match_tier == "exact"
    assert final == "def foo():\n    x = 2\n    return x\n"

    dup = "a = 1\nb = 2\na = 1\n"
    out_dup, final_dup = apply_edits_atomic(
        rel_path="mod.py",
        original_content=dup,
        hunks=[EditHunk(old_str="a = 1", new_str="a = 3")],
    )
    assert not out_dup.ok and final_dup is None
    assert "Ambiguous" in out_dup.message


def test_trailing_whitespace_and_indent_tolerance():
    src = "class Demo:\n    def calc(self, a):   \n        return a + 1\n"
    # L2: trailing whitespace mismatch
    out2, final2 = apply_edits_atomic(
        rel_path="demo.py",
        original_content=src,
        hunks=[EditHunk(old_str="    def calc(self, a):\n        return a + 1", new_str="    def calc(self, a):\n        return a + 2")],
    )
    assert out2.ok and out2.match_tier == "rstrip"
    assert final2 is not None and "return a + 2" in final2

    # L3: common indentation mismatch (model omitted 4 spaces)
    out3, final3 = apply_edits_atomic(
        rel_path="demo.py",
        original_content=src,
        hunks=[EditHunk(old_str="def calc(self, a):\n    return a + 1", new_str="def calc(self, a):\n    return a * 10")],
    )
    assert out3.ok and out3.match_tier == "indent"
    assert final3 is not None and "        return a * 10" in final3


def test_python_syntax_gate_rejects_broken_code():
    src = "def ok():\n    return 42\n"
    out, final = apply_edits_atomic(
        rel_path="broken.py",
        original_content=src,
        hunks=[EditHunk(old_str="    return 42", new_str="    return (42")],
    )
    assert not out.ok and final is None
    assert "SyntaxError" in out.message


def test_closest_match_diagnostic_and_atomic_multi_hunk():
    src = "def alpha():\n    val = 10\n    return val\n\ndef beta():\n    return 20\n"
    # Second hunk fails -> entire edit rejected atomically
    out, final = apply_edits_atomic(
        rel_path="m.py",
        original_content=src,
        hunks=[
            EditHunk(old_str="val = 10", new_str="val = 99"),
            EditHunk(old_str="    return 200\n", new_str="    return 300\n"),
        ],
    )
    assert not out.ok and final is None
    assert "Closest match" in out.message or "not found" in out.message
