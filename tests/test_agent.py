"""
Unit tests for Agentic Tool-Use and ReAct Autonomous Loop in pure NumPy/Python.
Verifies:
1. Tool registration, schema generation, and execution.
2. Built-in tools: calculator, memory store, lookup.
3. ReAct loop step progression and observation feedback.
4. Autonomous error recovery on invalid JSON tool input.
"""

import pytest
import json
from mini_transformer.agent import (
    Tool,
    ToolRegistry,
    make_calculator_tool,
    make_memory_store_tool,
    make_lookup_tool,
    ReActAgent,
    AgentStep,
)


def test_tool_registry_and_schema():
    reg = ToolRegistry()
    calc = make_calculator_tool()
    reg.register(calc)

    assert reg.get("calculator") is not None
    assert reg.get("non_existent") is None

    schemas = reg.get_schemas()
    assert len(schemas) == 1
    assert schemas[0]["function"]["name"] == "calculator"
    assert "parameters" in schemas[0]["function"]


def test_calculator_tool_evaluations():
    calc = make_calculator_tool()
    assert calc.execute(expression="2 + 3 * 4") == "14"
    assert calc.execute(expression="sqrt(144) + 10") == "22"
    assert calc.execute(expression="2 ** 8") == "256"
    assert "Error" in calc.execute(expression="invalid(syntax")


def test_memory_store_tool_operations():
    mem = make_memory_store_tool()
    mem.execute(action="set", key="user_id", value="101")
    assert mem.execute(action="get", key="user_id") == "101"
    assert "user_id" in mem.execute(action="list")
    mem.execute(action="clear")
    assert "not found" in mem.execute(action="get", key="user_id")


def test_lookup_tool_keyword_search():
    docs = {
        "readme.txt": "Mini-transformer v1.2.0 introduces GRPO and ReAct.",
        "config.json": "Learning rate is 5e-5.",
    }
    lookup = make_lookup_tool(docs)
    res = lookup.execute(query="ReAct")
    assert "[readme.txt]" in res
    assert "GRPO" in res

    res_empty = lookup.execute(query="unknown_term_xyz")
    assert "No matches found" in res_empty


def test_react_agent_autonomous_execution():
    reg = ToolRegistry()
    reg.register(make_calculator_tool())
    agent = ReActAgent(registry=reg, max_iterations=4)

    # 1. Automatic heuristic calculation test
    result = agent.run("Berapa hasil dari 12 * 12?")
    assert result.success is True
    assert "144" in result.final_answer
    assert result.tool_calls_count >= 1

    # 2. Simulator multi-step test
    def multi_step_sim(query, steps):
        if len(steps) == 0:
            return (
                "Thought: First calculate 50 * 2.\n"
                "Action: calculator\n"
                "Action Input: {\"expression\": \"50 * 2\"}"
            )
        else:
            return "Thought: Done.\nFinal Answer: Nilai akhirnya adalah 100."

    res_sim = agent.run("Hitung 50 * 2", simulator_step_fn=multi_step_sim)
    assert res_sim.success is True
    assert "100" in res_sim.final_answer
    assert len(res_sim.steps) == 2


def test_react_agent_error_feedback_recovery():
    reg = ToolRegistry()
    reg.register(make_calculator_tool())
    agent = ReActAgent(registry=reg, max_iterations=3)

    def error_sim(query, steps):
        if len(steps) == 0:
            # Emit invalid tool call
            return "Thought: Try bad tool.\nAction: unknown_tool\nAction Input: {}"
        else:
            return "Thought: Recovered.\nFinal Answer: Recovered successfully."

    res = agent.run("Test recovery", simulator_step_fn=error_sim)
    assert res.success is True
    assert "Error:" in res.steps[0].observation
    assert "Recovered" in res.final_answer
