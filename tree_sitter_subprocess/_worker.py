"""Subprocess worker — specialized to one language at startup."""

from __future__ import annotations

import importlib
from typing import Any, TYPE_CHECKING
from multiprocessing.connection import Connection

if TYPE_CHECKING:
    from tree_sitter import Node


def _serialize(node: Node) -> dict[str, Any]:
    children = []
    for i, child in enumerate(node.children):
        d = _serialize(child)
        d["field"] = node.field_name_for_child(i)
        children.append(d)
    return {
        "type": node.type,
        "is_named": node.is_named,
        "start_byte": node.start_byte,
        "end_byte": node.end_byte,
        "start_point": list(node.start_point),
        "end_point": list(node.end_point),
        "children": children,
    }


def run(conn: Connection, language_name: str) -> None:
    from tree_sitter import Language, Parser

    try:
        mod = importlib.import_module(f"tree_sitter_{language_name}")
        parser = Parser(Language(mod.language()))
    except Exception as exc:
        conn.send(exc)
        return

    conn.send(None)  # ready

    while True:
        source = conn.recv()
        if source is None:
            break
        try:
            conn.send(_serialize(parser.parse(source).root_node))
        except Exception as exc:
            conn.send(exc)
            return
