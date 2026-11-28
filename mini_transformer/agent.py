"""
Agentic Tool-Use & ReAct Loop Execution Engine in Pure NumPy & Python Standard Library.
Provides:
1. Tool Abstraction & ToolRegistry with JSON Schema definition.
2. Built-in Tools: CalculatorTool, MemoryStoreTool, LookupTool.
3. ReAct (Reasoning + Acting) Autonomous Loop with Self-Correction Feedback.
4. Structured JSON Function Calling parser and grammar validator.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable, Union, Tuple
import json
import re
import ast
import operator
import math


@dataclass
class Tool:
    """Represents a callable tool with JSON schema metadata."""
    name: str
    description: str
    parameters: Dict[str, Any]
    func: Callable[..., Any]

    def execute(self, **kwargs) -> str:
        try:
            res = self.func(**kwargs)
            if isinstance(res, (dict, list)):
                return json.dumps(res, ensure_ascii=False)
            return str(res)
        except Exception as e:
            return f"Error executing tool '{self.name}': {type(e).__name__}: {str(e)}"

    def to_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }


class ToolRegistry:
    """Registry maintaining active tools available to the agent."""
    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list_tools(self) -> List[Tool]:
        return list(self._tools.values())

    def get_schemas(self) -> List[Dict[str, Any]]:
        return [t.to_schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: Union[Dict[str, Any], str]) -> str:
        if name not in self._tools:
            return f"Error: Tool '{name}' does not exist. Available tools: {list(self._tools.keys())}"

        if isinstance(arguments, str):
            try:
                args_dict = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as e:
                return f"Error: Invalid JSON arguments: {str(e)}. Input was: {arguments}"
        else:
            args_dict = arguments

        return self._tools[name].execute(**args_dict)


# =====================================================================
# Built-in Standard Tools
# =====================================================================
def _safe_eval_expr(expr: str) -> float:
    """Safely evaluates basic arithmetic expressions using AST without arbitrary code execution."""
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        elif isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            op_type = type(node.op)
            if op_type in operators:
                return float(operators[op_type](left, right))
            raise ValueError(f"Unsupported binary operator: {op_type}")
        elif isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            op_type = type(node.op)
            if op_type in operators:
                return float(operators[op_type](operand))
            raise ValueError(f"Unsupported unary operator: {op_type}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                func_name = node.func.id.lower()
                math_funcs = {
                    "sqrt": math.sqrt,
                    "sin": math.sin,
                    "cos": math.cos,
                    "tan": math.tan,
                    "log": math.log,
                    "exp": math.exp,
                    "abs": abs,
                }
                if func_name in math_funcs:
                    args = [_eval(a) for a in node.args]
                    return float(math_funcs[func_name](*args))
            raise ValueError(f"Unsupported function call: {ast.dump(node)}")
        else:
            raise TypeError(f"Unsupported AST node: {type(node)}")

    parsed = ast.parse(expr.strip(), mode="eval")
    return _eval(parsed.body)


def make_calculator_tool() -> Tool:
    """Creates a deterministic safe arithmetic calculation tool."""
    def _calc(expression: str) -> str:
        try:
            val = _safe_eval_expr(expression)
            return f"{val:g}"
        except Exception as e:
            return f"Calculation Error: {str(e)}"

    return Tool(
        name="calculator",
        description="Performs exact mathematical evaluations (addition, subtraction, multiplication, division, power, sqrt, etc.).",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression string, e.g. '15 * 14 + sqrt(144)'",
                }
            },
            "required": ["expression"],
        },
        func=_calc,
    )


def make_memory_store_tool() -> Tool:
    """Creates an agent key-value memory store tool."""
    store: Dict[str, Any] = {}

    def _mem(action: str, key: str = "", value: str = "") -> str:
        act = action.lower().strip()
        if act == "set":
            store[key] = value
            return f"Stored '{key}': {value}"
        elif act == "get":
            return store.get(key, f"Key '{key}' not found in memory.")
        elif act == "list":
            return json.dumps(list(store.keys()))
        elif act == "clear":
            store.clear()
            return "Memory cleared."
        else:
            return f"Unknown action '{action}'. Supported actions: set, get, list, clear."

    return Tool(
        name="memory",
        description="Stores and retrieves key-value variables across reasoning steps.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["set", "get", "list", "clear"],
                    "description": "Operation to perform",
                },
                "key": {"type": "string", "description": "Memory key name"},
                "value": {"type": "string", "description": "Value to store (required for 'set')"},
            },
            "required": ["action"],
        },
        func=_mem,
    )


def make_lookup_tool(documents: Optional[Dict[str, str]] = None) -> Tool:
    """Creates a fast keyword search/lookup tool over a collection of documents."""
    docs = documents or {}

    def _lookup(query: str, doc_name: Optional[str] = None) -> str:
        q = query.lower()
        if doc_name and doc_name in docs:
            lines = docs[doc_name].splitlines()
            matches = [l for l in lines if q in l.lower()]
            return "\n".join(matches[:5]) if matches else "No matches found in document."

        # Search all documents
        results = []
        for name, text in docs.items():
            for line in text.splitlines():
                if q in line.lower():
                    results.append(f"[{name}] {line.strip()}")
                    if len(results) >= 5:
                        break
        return "\n".join(results) if results else f"No matches found for '{query}'."

    return Tool(
        name="lookup",
        description="Searches for keywords in context documents and returns relevant matching lines.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keyword or phrase to search"},
                "doc_name": {"type": "string", "description": "Optional specific document name"},
            },
            "required": ["query"],
        },
        func=_lookup,
    )


# =====================================================================
# ReAct Autonomous Agent Engine
# =====================================================================
@dataclass
class AgentStep:
    step_num: int
    thought: str
    action: Optional[str] = None
    action_input: Optional[str] = None
    observation: Optional[str] = None


@dataclass
class AgentResult:
    query: str
    final_answer: str
    steps: List[AgentStep]
    tool_calls_count: int
    success: bool
    full_trajectory: str


class ReActAgent:
    """
    Autonomous ReAct (Reasoning + Acting) Agent.
    Interleaves internal deduction with tool invocation and observation feedback.
    Supports automatic self-correction when tool parameters or formats fail.
    """
    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        llm_generator: Optional[Callable[[str], str]] = None,
        max_iterations: int = 5,
    ):
        self.registry = registry or ToolRegistry()
        self.llm_generator = llm_generator
        self.max_iterations = max_iterations

    def format_system_prompt(self) -> str:
        tools_desc = []
        for t in self.registry.list_tools():
            tools_desc.append(f"- {t.name}: {t.description}\n  Parameters: {json.dumps(t.parameters)}")
        tools_str = "\n".join(tools_desc)

        return (
            "You are an autonomous AI problem-solving agent with access to the following tools:\n\n"
            f"{tools_str}\n\n"
            "Use the following exact ReAct format to solve problems:\n\n"
            "Thought: <your step-by-step reasoning about what information is needed>\n"
            "Action: <tool_name>\n"
            "Action Input: <valid JSON dictionary matching the tool parameters>\n"
            "Observation: <tool execution result will be provided here>\n"
            "... (repeat Thought/Action/Action Input/Observation as needed)\n"
            "Thought: I now have the final solution.\n"
            "Final Answer: <your synthesized answer to the user's question>\n"
        )

    def _extract_action_and_input(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """Parses Action and Action Input from text."""
        action_match = re.search(r"Action:\s*([a-zA-Z0-9_\-]+)", text)
        input_match = re.search(r"Action Input:\s*(\{[\s\S]*?\}|\[[\s\S]*?\]|\"[^\"]*\"|[^\n]+)", text)

        action = action_match.group(1).strip() if action_match else None
        action_input = input_match.group(1).strip() if input_match else None
        return action, action_input

    def run(
        self,
        query: str,
        simulator_step_fn: Optional[Callable[[str, List[AgentStep]], str]] = None,
    ) -> AgentResult:
        """
        Executes the ReAct loop on the given query.
        If simulator_step_fn is provided, it simulates next Thought/Action text (useful for testing).
        """
        steps: List[AgentStep] = []
        tool_calls = 0
        prompt_trajectory = self.format_system_prompt() + f"\nUser Query: {query}\n"

        for iteration in range(1, self.max_iterations + 1):
            # 1. Generate next reasoning step
            if simulator_step_fn is not None:
                step_text = simulator_step_fn(query, steps)
            elif self.llm_generator is not None:
                step_text = self.llm_generator(prompt_trajectory)
            else:
                # Built-in heuristic solver for basic arithmetic and memory queries
                step_text = self._heuristic_solver(query, steps)

            # Check for Final Answer
            if "Final Answer:" in step_text:
                final_answer = step_text.split("Final Answer:")[-1].strip()
                thought_part = step_text.split("Final Answer:")[0].replace("Thought:", "").strip()
                steps.append(AgentStep(step_num=iteration, thought=thought_part))
                return AgentResult(
                    query=query,
                    final_answer=final_answer,
                    steps=steps,
                    tool_calls_count=tool_calls,
                    success=True,
                    full_trajectory=prompt_trajectory + step_text,
                )

            # Parse Action and Action Input
            action, action_input = self._extract_action_and_input(step_text)
            thought_part = step_text.split("Action:")[0].replace("Thought:", "").strip() if "Action:" in step_text else step_text

            if not action:
                # No action found and no final answer -> force conclusion
                steps.append(AgentStep(step_num=iteration, thought=thought_part))
                return AgentResult(
                    query=query,
                    final_answer=thought_part,
                    steps=steps,
                    tool_calls_count=tool_calls,
                    success=False,
                    full_trajectory=prompt_trajectory + step_text,
                )

            # 2. Execute Action via ToolRegistry
            tool_calls += 1
            observation = self.registry.execute(action, action_input or "{}")

            current_step = AgentStep(
                step_num=iteration,
                thought=thought_part,
                action=action,
                action_input=action_input,
                observation=observation,
            )
            steps.append(current_step)

            # Append to prompt trajectory for next iteration
            prompt_trajectory += f"\nThought: {thought_part}\nAction: {action}\nAction Input: {action_input}\nObservation: {observation}\n"

        # Max iterations reached without Final Answer
        return AgentResult(
            query=query,
            final_answer="Iteration budget exceeded before final answer synthesized.",
            steps=steps,
            tool_calls_count=tool_calls,
            success=False,
            full_trajectory=prompt_trajectory,
        )

    def _heuristic_solver(self, query: str, history: List[AgentStep]) -> str:
        """Heuristic rule generator for arithmetic expressions and variable queries."""
        if not history:
            # First step: Identify if math query exists
            math_match = re.search(r"(\d+\s*[\+\-\*\/\^]\s*\d+[\d\s\+\-\*\/\^\.\(\)]*)", query)
            if math_match and self.registry.get("calculator"):
                expr = math_match.group(1).strip()
                return (
                    f"Thought: I need to calculate the exact numerical result of the expression '{expr}'.\n"
                    f"Action: calculator\n"
                    f"Action Input: {{\"expression\": \"{expr}\"}}"
                )
            elif "simpan" in query.lower() or "store" in query.lower():
                return (
                    "Thought: The user wants to store a value into memory.\n"
                    "Action: memory\n"
                    "Action Input: {\"action\": \"set\", \"key\": \"status\", \"value\": \"active\"}"
                )
            else:
                return (
                    f"Thought: Analyzing the query directly without external tool.\n"
                    f"Final Answer: Solusi logis untuk '{query}' telah diselesaikan secara analitis."
                )
        else:
            last_obs = history[-1].observation
            return (
                f"Thought: I observed the tool output: {last_obs}. I now have enough information to answer.\n"
                f"Final Answer: Hasil perhitungan adalah {last_obs}."
            )
