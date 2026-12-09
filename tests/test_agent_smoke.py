"""Smoke test cho agent module."""

import pytest

from agent import AgentState, build_agent
from agent.tools import ask_receipt, search_regulations


def test_agent_state_is_typed_dict() -> None:
    state: AgentState = {"messages": [], "answer": None}
    assert state["messages"] == []


@pytest.mark.parametrize(
    ("fn", "args"),
    [(build_agent, ()), (ask_receipt, (None, "q")), (search_regulations, ("q",))],
)
def test_stubs_raise(fn, args) -> None:
    with pytest.raises(NotImplementedError):
        fn(*args)
