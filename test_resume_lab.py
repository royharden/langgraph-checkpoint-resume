"""Resume tests against the pinned LangGraph checkpointers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from resume_lab import (
    EffectLedger,
    assert_completed_once,
    compile_graph,
    memory_checkpointer,
    resume_ship,
    run_repeat_without_checkpoint,
    run_until_ship_fails,
)


def test_sqlite_reopen_does_not_repeat_completed_effects(tmp_path: Path) -> None:
    """A new saver on the same file resumes at ship and skips earlier writes."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    ledger = EffectLedger(tmp_path / "ledger.sqlite")
    checkpoint = str(tmp_path / "checkpoints.sqlite")
    thread_id = "order-1001"
    with SqliteSaver.from_conn_string(checkpoint) as saver:
        graph = compile_graph(ledger, saver)
        run_until_ship_fails(graph, ledger, thread_id, "ord-1001")
        assert ledger.nodes(thread_id) == ["reserve", "charge"]
        assert graph.get_state({"configurable": {"thread_id": thread_id}}).next == ("ship",)

    with SqliteSaver.from_conn_string(checkpoint) as saver:
        graph = compile_graph(ledger, saver)
        result = resume_ship(graph, thread_id)
        assert result["log"] == ["reserve", "charge", "ship"]
        assert result["order_id"] == "ord-1001"
        assert graph.get_state({"configurable": {"thread_id": thread_id}}).next == ()

    assert_completed_once(ledger.nodes(thread_id))


def test_memory_resume_skips_completed_effects(tmp_path: Path) -> None:
    ledger = EffectLedger(tmp_path / "ledger.sqlite")
    thread_id = "order-1002"
    graph = compile_graph(ledger, memory_checkpointer())
    run_until_ship_fails(graph, ledger, thread_id, "ord-1002")
    assert ledger.nodes(thread_id) == ["reserve", "charge"]
    result = resume_ship(graph, thread_id)
    assert result["log"] == ["reserve", "charge", "ship"]
    assert_completed_once(ledger.nodes(thread_id))


def test_threads_do_not_share_ledgers_or_checkpoints(tmp_path: Path) -> None:
    ledger = EffectLedger(tmp_path / "ledger.sqlite")
    graph = compile_graph(ledger, memory_checkpointer())
    run_until_ship_fails(graph, ledger, "order-a", "ord-a")
    run_until_ship_fails(graph, ledger, "order-b", "ord-b")
    resume_ship(graph, "order-a")
    assert ledger.nodes("order-a") == ["reserve", "charge", "ship"]
    assert ledger.nodes("order-b") == ["reserve", "charge"]
    assert graph.get_state({"configurable": {"thread_id": "order-b"}}).next == ("ship",)


def test_negative_control_repeat_fails_the_same_assertion(tmp_path: Path) -> None:
    """The acceptance check fails when completed writes are allowed to repeat."""
    ledger = EffectLedger(tmp_path / "ledger.sqlite")
    nodes = run_repeat_without_checkpoint(ledger, "order-neg", "ord-neg")
    assert nodes == ["reserve", "charge", "reserve", "charge", "ship"]
    with pytest.raises(AssertionError, match="completed side effects repeated"):
        assert_completed_once(nodes)


def test_pinned_runtime_modules() -> None:
    import importlib.metadata as metadata

    import langgraph.checkpoint.memory as memory
    import langgraph.checkpoint.sqlite as sqlite_saver
    from langgraph.graph import StateGraph

    assert metadata.version("langgraph") == "1.2.18"
    assert metadata.version("langgraph-checkpoint") == "4.3.1"
    assert metadata.version("langgraph-checkpoint-sqlite") == "3.1.2"
    assert metadata.version("langgraph-prebuilt") == "1.1.1"
    assert metadata.version("langgraph-sdk") == "0.4.10"
    assert StateGraph.__module__ == "langgraph.graph.state"
    assert memory.InMemorySaver.__module__ == "langgraph.checkpoint.memory"
    assert sqlite_saver.SqliteSaver.__module__ == "langgraph.checkpoint.sqlite"
