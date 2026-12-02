"""Checkpoint resume after a later node fails.

Uses the pinned LangGraph runtime. Completed nodes write an external ledger
row and must not write it again when the failed node is resumed. This is not
a RetryPolicy lab and it does not deduplicate a write inside the failed node.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Annotated

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_TRACING"] = "false"

import operator
from typing_extensions import TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph


class CarrierDown(RuntimeError):
    """Synthetic failure raised before the ship ledger write."""


class OrderState(TypedDict):
    thread_id: str
    order_id: str
    log: Annotated[list[str], operator.add]


class EffectLedger:
    """Append-only side effects outside the checkpoint."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS effects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    node TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ship_plan (
                    thread_id TEXT PRIMARY KEY,
                    failures_left INTEGER NOT NULL
                )
                """
            )

    def arm_ship_failure(self, thread_id: str, count: int = 1) -> None:
        if type(count) is not int or count < 1:
            raise ValueError("count must be a positive integer")
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                """
                INSERT INTO ship_plan (thread_id, failures_left)
                VALUES (?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET failures_left = excluded.failures_left
                """,
                (thread_id, count),
            )

    def consume_ship_failure(self, thread_id: str) -> bool:
        with sqlite3.connect(self.path) as conn:
            row = conn.execute(
                "SELECT failures_left FROM ship_plan WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            left = 0 if row is None else int(row[0])
            if left <= 0:
                return False
            conn.execute(
                "UPDATE ship_plan SET failures_left = ? WHERE thread_id = ?",
                (left - 1, thread_id),
            )
            return True

    def record(self, thread_id: str, node: str) -> None:
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                "INSERT INTO effects (thread_id, node) VALUES (?, ?)",
                (thread_id, node),
            )

    def nodes(self, thread_id: str) -> list[str]:
        with sqlite3.connect(self.path) as conn:
            rows = conn.execute(
                "SELECT node FROM effects WHERE thread_id = ? ORDER BY id",
                (thread_id,),
            ).fetchall()
        return [row[0] for row in rows]


def config_for(thread_id: str) -> dict:
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("thread_id must be a nonempty string")
    return {"configurable": {"thread_id": thread_id}, "callbacks": []}


def compile_graph(ledger: EffectLedger, checkpointer):
    """reserve -> charge -> ship. ship fails before its ledger write."""

    def reserve(state: OrderState) -> dict:
        ledger.record(state["thread_id"], "reserve")
        return {"log": ["reserve"]}

    def charge(state: OrderState) -> dict:
        ledger.record(state["thread_id"], "charge")
        return {"log": ["charge"]}

    def ship(state: OrderState) -> dict:
        if ledger.consume_ship_failure(state["thread_id"]):
            raise CarrierDown("synthetic carrier rejected the label")
        ledger.record(state["thread_id"], "ship")
        return {"log": ["ship"]}

    builder = StateGraph(OrderState)
    builder.add_node("reserve", reserve)
    builder.add_node("charge", charge)
    builder.add_node("ship", ship)
    builder.add_edge(START, "reserve")
    builder.add_edge("reserve", "charge")
    builder.add_edge("charge", "ship")
    builder.add_edge("ship", END)
    return builder.compile(checkpointer=checkpointer)


def initial_state(thread_id: str, order_id: str) -> OrderState:
    return {
        "thread_id": thread_id,
        "order_id": order_id,
        "log": [],
    }


def run_until_ship_fails(graph, ledger: EffectLedger, thread_id: str, order_id: str) -> None:
    ledger.arm_ship_failure(thread_id)
    try:
        graph.invoke(
            initial_state(thread_id, order_id),
            config_for(thread_id),
            durability="sync",
        )
    except CarrierDown:
        return
    raise RuntimeError("ship was expected to fail before its ledger write")


def resume_ship(graph, thread_id: str) -> dict:
    config = config_for(thread_id)
    snapshot = graph.get_state(config)
    if snapshot.next != ("ship",):
        raise ValueError(f"expected to resume at ship, next={snapshot.next!r}")
    # None continues the saved thread. A new input dict would start again.
    return graph.invoke(None, config, durability="sync")


def run_repeat_without_checkpoint(ledger: EffectLedger, thread_id: str, order_id: str) -> list[str]:
    """Fresh invokes. Completed ledger rows repeat because nothing is resumed."""
    ledger.arm_ship_failure(thread_id)
    graph = compile_graph(ledger, None)
    try:
        graph.invoke(initial_state(thread_id, order_id))
    except CarrierDown:
        pass
    else:
        raise RuntimeError("ship was expected to fail")
    graph.invoke(initial_state(thread_id, order_id))
    return ledger.nodes(thread_id)


def assert_completed_once(nodes: list[str]) -> None:
    if nodes != ["reserve", "charge", "ship"]:
        raise AssertionError(f"completed side effects repeated or missing: {nodes}")


def memory_checkpointer():
    return InMemorySaver()


if __name__ == "__main__":
    import json
    import tempfile
    from langgraph.checkpoint.sqlite import SqliteSaver

    with tempfile.TemporaryDirectory(prefix="w88-demo-") as directory:
        root = Path(directory)
        ledger = EffectLedger(root / "ledger.sqlite")
        with SqliteSaver.from_conn_string(str(root / "checkpoints.sqlite")) as saver:
            graph = compile_graph(ledger, saver)
            run_until_ship_fails(graph, ledger, "demo-01", "ord-01")
            before = ledger.nodes("demo-01")
            result = resume_ship(graph, "demo-01")
        print(json.dumps({"before": before, "after": ledger.nodes("demo-01"), "log": result["log"]}))
