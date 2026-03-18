"""
Tests for tree_sitter_subprocess.

Key properties verified:
  1. Language modules are never imported in the parent process.
  2. ImportError in the child propagates cleanly to the caller.
  3. Real source parses correctly, with text/byte accessors intact.
"""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager

import pytest

import tree_sitter_subprocess as tsp
from tree_sitter_subprocess import Node, ParseResult, ParserPool, _wrap

BASH_SOURCE = b"""\
#!/usr/bin/env bash
greet() {
    local name="$1"
    echo "Hello, $name!"
}
greet world
"""

PYTHON_SOURCE = b"import sys\nprint(sys.path)\n"


@contextmanager
def assert_no_ts_imports():
    """Fail if any tree_sitter core or language module is imported in the parent."""
    before = set(sys.modules)
    yield
    added = set(sys.modules) - before
    leaked = {m for m in added if m == "tree_sitter" or m.startswith("tree_sitter_")}
    assert not leaked, f"Parent process gained tree-sitter imports: {leaked}"


# ---------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------


def test_language_not_imported_in_parent():
    """Neither tree_sitter nor the language module should appear in the parent."""
    with assert_no_ts_imports():
        tsp.parse("bash", source=b"echo hi\n")


def test_import_error_propagates():
    """An unknown language name must raise ImportError in the caller, not hang."""
    with pytest.raises(ImportError):
        tsp.parse("_no_such_language_xyz", source=b"")


# ---------------------------------------------------------------------------
# Parent-side validation (no child should be spawned for these)
# ---------------------------------------------------------------------------


def test_str_source_raises_before_spawn(monkeypatch):
    """Passing str instead of bytes must raise TypeError in the parent."""
    spawned = []
    monkeypatch.setattr(tsp, "_Worker", lambda lang: spawned.append(lang))

    with pytest.raises(TypeError, match="bytes"):
        tsp._pool.parse("bash", source="echo hi\n")

    assert not spawned, "a worker was spawned despite invalid input"


def test_no_source_raises_before_spawn(monkeypatch):
    """Calling parse with neither path nor source must raise ValueError."""
    spawned = []
    monkeypatch.setattr(tsp, "_Worker", lambda lang: spawned.append(lang))

    with pytest.raises(ValueError, match="path or source"):
        tsp._pool.parse("bash")

    assert not spawned


# ---------------------------------------------------------------------------
# Basic parsing
# ---------------------------------------------------------------------------


def test_parse_returns_parse_result():
    with assert_no_ts_imports():
        result = tsp.parse("bash", source=BASH_SOURCE)
    assert isinstance(result, ParseResult)


def test_root_is_program():
    with assert_no_ts_imports():
        result = tsp.parse("bash", source=BASH_SOURCE)
    assert result.root.type == "program"


def test_root_spans_full_source():
    with assert_no_ts_imports():
        result = tsp.parse("bash", source=BASH_SOURCE)
    assert result.root.start_byte == 0
    assert result.root.end_byte == len(BASH_SOURCE)


def test_parse_from_file(tmp_path):
    f = tmp_path / "hello.sh"
    f.write_bytes(BASH_SOURCE)
    with assert_no_ts_imports():
        result = tsp.parse("bash", path=f)
    assert result.root.type == "program"
    assert result.source == BASH_SOURCE


# ---------------------------------------------------------------------------
# Node / _serialize / _wrap
# ---------------------------------------------------------------------------


def test_node_serialize_wrap():
    """
    Exercises Node, _serialize (via the worker), and _wrap end-to-end using a
    simple Python snippet whose grammar is stable.
    """
    with assert_no_ts_imports():
        result = tsp.parse("python", source=PYTHON_SOURCE)

    root = result.root

    # _wrap produced the right top-level Node
    assert isinstance(root, Node)
    assert root.type == "module"
    assert root.start_byte == 0
    assert root.end_byte == len(PYTHON_SOURCE)
    assert root.start_point == (0, 0)
    assert root.text == PYTHON_SOURCE

    # Two statements at the top level
    stmts = [c for c in root.children if c.is_named]
    assert len(stmts) == 2
    assert stmts[0].type == "import_statement"
    assert stmts[1].type == "expression_statement"

    # Every node's text matches the source slice
    for node in root.walk():
        assert node.text == PYTHON_SOURCE[node.start_byte : node.end_byte]

    # Identifiers we expect are all present
    identifiers = {n.text for n in root.walk() if n.type == "identifier"}
    assert b"sys" in identifiers
    assert b"print" in identifiers
    assert b"path" in identifiers

    # At least some children carry field names (_serialize sets them)
    all_fields = {n.field for n in root.walk() if n.field is not None}
    assert all_fields, "expected at least some nodes to have field names"

    # child_by_field works on the call node
    call = next(n for n in root.walk() if n.type == "call")
    assert call.child_by_field("function") is not None
    assert call.child_by_field("function").text == b"print"
    assert call.child_by_field("nonexistent") is None
    assert call.children_by_field("arguments") != []

    # to_dict mirrors the Node structure and is JSON-serializable
    d = root.to_dict()
    json.dumps(d)  # must not raise
    assert d["type"] == "module"
    assert d["start_byte"] == root.start_byte
    assert d["end_byte"] == root.end_byte
    assert d["start_point"] == list(root.start_point)
    assert d["end_point"] == list(root.end_point)
    assert isinstance(d["children"], list)

    # _wrap round-trips cleanly through to_dict
    rewrapped = _wrap(d, PYTHON_SOURCE)
    assert rewrapped.type == root.type
    assert rewrapped.start_byte == root.start_byte
    assert rewrapped.end_byte == root.end_byte
    assert rewrapped.text == root.text
    assert len(rewrapped.children) == len(root.children)


def test_start_end_byte_consistent():
    result = tsp.parse("bash", source=BASH_SOURCE)
    for node in result.root.walk():
        assert node.start_byte <= node.end_byte
        assert node.text == BASH_SOURCE[node.start_byte : node.end_byte]


def test_start_point_end_point_are_tuples():
    result = tsp.parse("bash", source=BASH_SOURCE)
    assert isinstance(result.root.start_point, tuple)
    assert isinstance(result.root.end_point, tuple)
    assert len(result.root.start_point) == 2


# ---------------------------------------------------------------------------
# Known limitations
# ---------------------------------------------------------------------------


def test_deeply_nested_expression_hits_recursion_limit():
    """
    _serialize is recursive, so a deep AST (e.g. a long chain of binary
    operators) hits Python's recursion limit inside the child process.  The
    worker crashes, the pipe is broken, and the parent sees EOFError.

    Since these successfully parse in the child, but fail in conversion, we
    could rewrite _serialize to use an explicit stack perhaps?
    """
    # Produces "0+1+2+...+3999" — a left-recursive binary_operator chain
    # ~4000 levels deep, well past the default recursion limit of 1000.
    source = "+".join(map(str, range(4000))).encode()
    with assert_no_ts_imports():
        with pytest.raises(RecursionError):
            tsp.parse("python", source=source)


# ---------------------------------------------------------------------------
# Pool / freelist
# ---------------------------------------------------------------------------


def test_pool_reuses_worker():
    """The same worker should be reused across sequential parses."""
    pool = ParserPool(max_idle=1)
    pool.parse("bash", source=b"echo a\n")
    assert len(pool._free.get("bash", [])) == 1

    pool.parse("bash", source=b"echo b\n")
    assert len(pool._free.get("bash", [])) == 1  # same worker returned

    pool.drain()


def test_pool_discards_excess_workers():
    """Workers beyond max_idle are closed on checkin; the first arrival is kept."""
    pool = ParserPool(max_idle=1)
    closed = []

    class FakeWorker:
        def close(self):
            closed.append(self)

    w1, w2, w3 = FakeWorker(), FakeWorker(), FakeWorker()
    pool._checkin("bash", w1)
    pool._checkin("bash", w2)  # exceeds max_idle=1, should be closed
    pool._checkin("bash", w3)  # same

    assert pool._free["bash"] == [w1]
    assert closed == [w2, w3]


def test_pool_stores_multiple_languages():
    """Idle workers for different languages coexist in the pool."""
    pool = ParserPool(max_idle=1)
    with assert_no_ts_imports():
        pool.parse("bash", source=b"echo hi\n")
        pool.parse("python", source=b"print('hi')\n")
    assert len(pool._free.get("bash", [])) == 1
    assert len(pool._free.get("python", [])) == 1
    pool.drain()


def test_pool_drain_clears_all():
    pool = ParserPool(max_idle=2)
    pool.parse("bash", source=b"echo a\n")
    pool.drain()
    assert pool._free == {}


def test_pool_import_error_does_not_corrupt_pool():
    """A failed spawn must not leave junk in the freelist."""
    pool = ParserPool(max_idle=2)
    with pytest.raises(ImportError):
        pool.parse("_no_such_language_xyz", source=b"")
    assert pool._free.get("_no_such_language_xyz", []) == []
