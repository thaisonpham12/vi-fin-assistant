"""Smoke test cho agent module."""

import pytest

from agent import AgentState, build_agent
from agent.tools import extract_receipt, search_regulations


def test_agent_state_is_typed_dict() -> None:
    state: AgentState = {"messages": [], "answer": None}
    assert state["messages"] == []


@pytest.mark.parametrize(
    ("fn", "args"),
    [(build_agent, ()), (extract_receipt, (None,)), (search_regulations, ("q",))],
)
def test_stubs_raise(fn, args) -> None:
    with pytest.raises(NotImplementedError):
        fn(*args)
