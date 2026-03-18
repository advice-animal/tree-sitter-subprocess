from __future__ import annotations

import threading
from dataclasses import dataclass
from multiprocessing import Process
from multiprocessing.connection import Connection, Pipe
from pathlib import Path
from typing import Iterator, Any


@dataclass
class Node:
    type: str
    is_named: bool
    start_byte: int
    end_byte: int
    start_point: tuple[int, int]
    end_point: tuple[int, int]
    field: str | None
    children: list[Node]
    _source: bytes

    @property
    def text(self) -> bytes:
        return self._source[self.start_byte : self.end_byte]

    def child_by_field(self, name: str) -> Node | None:
        return next((c for c in self.children if c.field == name), None)

    def children_by_field(self, name: str) -> list[Node]:
        return [c for c in self.children if c.field == name]

    def walk(self) -> Iterator[Node]:
        yield self
        for child in self.children:
            yield from child.walk()

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "is_named": self.is_named,
            "start_byte": self.start_byte,
            "end_byte": self.end_byte,
            "start_point": list(self.start_point),
            "end_point": list(self.end_point),
            "field": self.field,
            "children": [c.to_dict() for c in self.children],
        }


def _wrap(d: dict[str, Any], source: bytes) -> Node:
    return Node(
        type=d["type"],
        is_named=d["is_named"],
        start_byte=d["start_byte"],
        end_byte=d["end_byte"],
        start_point=tuple(d["start_point"]),
        end_point=tuple(d["end_point"]),
        field=d.get("field"),
        children=[_wrap(c, source) for c in d["children"]],
        _source=source,
    )


@dataclass
class ParseResult:
    source: bytes
    root: Node


# --- per-language worker process ---


def _run_worker(conn: Connection, language: str) -> None:
    from tree_sitter_subprocess._worker import run

    run(conn, language)


class _Worker:
    """A single subprocess specialized for one language."""

    def __init__(self, language: str) -> None:
        self.language = language
        parent, child = Pipe()
        self._conn = parent
        self._proc = Process(target=_run_worker, args=(child, language), daemon=True)
        self._proc.start()
        child.close()

        ready = self._conn.recv()  # None = ok, Exception = startup failure
        if isinstance(ready, Exception):
            self._proc.join()
            raise ready

    def parse(self, source: bytes) -> dict[str, Any]:
        self._conn.send(source)
        result = self._conn.recv()
        if isinstance(result, Exception):
            raise result
        assert isinstance(result, dict)
        return result

    def close(self) -> None:
        try:
            self._conn.send(None)
            self._proc.join(timeout=5)
        except Exception:
            self._proc.kill()


# --- pool ---


class ParserPool:
    """A freelist of per-language worker processes.

    At most `max_idle` idle workers are kept per language; extras are shut down.
    """

    def __init__(self, max_idle: int = 2) -> None:
        self._max_idle = max_idle
        self._free: dict[str, list[_Worker]] = {}
        self._lock = threading.Lock()

    def _checkout(self, language: str) -> _Worker:
        with self._lock:
            workers = self._free.get(language)
            if workers:
                return workers.pop()
        return _Worker(language)  # spawn outside lock

    def _checkin(self, language: str, worker: _Worker) -> None:
        with self._lock:
            workers = self._free.setdefault(language, [])
            if len(workers) < self._max_idle:
                workers.append(worker)
                return
        worker.close()  # over the limit, shut it down outside lock

    def parse(
        self,
        language: str,
        path: str | Path | None = None,
        source: bytes | None = None,
    ) -> ParseResult:
        if path is not None and source is None:
            source = Path(path).read_bytes()
        if source is None:
            raise ValueError("must provide path or source")
        if not isinstance(source, bytes):
            raise TypeError(f"source must be bytes, not {type(source).__name__}")

        worker = self._checkout(language)
        try:
            tree_dict = worker.parse(source)
        except Exception:
            worker.close()  # don't return a broken worker to the pool
            raise
        self._checkin(language, worker)
        return ParseResult(source=source, root=_wrap(tree_dict, source))

    def drain(self) -> None:
        """Shut down all idle workers."""
        with self._lock:
            workers = [w for ws in self._free.values() for w in ws]
            self._free.clear()
        for w in workers:
            w.close()


# module-level default pool
_pool = ParserPool()


def parse(
    language: str,
    path: str | Path | None = None,
    source: bytes | None = None,
) -> ParseResult:
    return _pool.parse(language, path=path, source=source)
