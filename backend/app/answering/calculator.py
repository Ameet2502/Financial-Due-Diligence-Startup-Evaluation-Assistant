"""Arithmetic done by code, not by the language model.

Language models copy numbers well but add and divide them unreliably. The
model is told to write a calculation as

    {{calc: 3800000 / 210000 | 1}}

(an expression, then the number of decimals to show). While the answer is
streaming, `CalcStream` swaps each such marker for the exact result, so the
user only ever sees numbers computed here. It works with any model provider
because it needs no tool-calling support and no second model call.

The evaluator parses the expression into a syntax tree and allows only
numbers, + - * / **, unary minus and parentheses. Nothing is ever executed.
"""

from __future__ import annotations

import ast
import math
import re
import warnings
from dataclasses import dataclass, field

_OPEN = "{{"
_CLOSE = "}}"
_MAX_MARKER_CHARS = 300
_MAX_ABS = 1e18
_MARKER = re.compile(r"^\{\{\s*calc\s*:\s*(?P<expr>[^|{}]+?)\s*(?:\|\s*(?P<decimals>\d)\s*)?\}\}$", re.S | re.I)
CALC_FAILED_TEXT = "(calculation not possible)"


class CalculationError(ValueError):
    pass


@dataclass
class Calculation:
    expression: str
    result: float | None
    text: str
    inputs: list[float] = field(default_factory=list)


def evaluate(expression: str) -> tuple[float, list[float]]:
    """Return (value, literal inputs). Raises CalculationError on anything unusual."""
    cleaned = re.sub(r"[$€£₹\s]", "", expression.replace("×", "*").replace("÷", "/").replace("−", "-"))
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    if not cleaned or len(cleaned) > 200:
        raise CalculationError("empty or too long")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(cleaned, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise CalculationError("not a valid expression") from exc
    inputs: list[float] = []

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = float(node.value)
            inputs.append(value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            inner = walk(node.operand)
            value = -inner if isinstance(node.op, ast.USub) else inner
        elif isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, ast.Div):
                if right == 0:
                    raise CalculationError("division by zero")
                value = left / right
            elif isinstance(node.op, ast.Pow):  # needed for CAGR
                if left <= 0 or abs(right) > 50:
                    raise CalculationError("power out of range")
                try:
                    value = left**right
                except OverflowError as exc:
                    raise CalculationError("result too large") from exc
            else:
                raise CalculationError("operator not allowed")
        else:
            raise CalculationError("only numbers and + - * / ** ( ) are allowed")
        if not math.isfinite(value) or abs(value) > _MAX_ABS:
            raise CalculationError("result too large")
        return value

    return walk(tree.body), inputs


def run_marker(marker: str) -> Calculation:
    match = _MARKER.match(marker.strip())
    if not match:
        return Calculation(marker.strip("{} ").strip(), None, CALC_FAILED_TEXT)
    expression = " ".join(match["expr"].split())
    try:
        value, inputs = evaluate(expression)
    except CalculationError:
        return Calculation(expression, None, CALC_FAILED_TEXT)
    decimals = int(match["decimals"]) if match["decimals"] is not None else (0 if abs(value) >= 1000 else 2)
    rounded = math.copysign(math.floor(abs(value) * 10**decimals + 0.5 + 1e-9) / 10**decimals, value)
    text = f"{rounded if rounded else 0.0:,.{decimals}f}"
    return Calculation(expression, value, text, inputs)


class CalcStream:
    """Feeds on model tokens and emits text with every marker already computed.
    Text is held back only while a marker is open, so streaming stays smooth."""

    def __init__(self) -> None:
        self._buffer = ""
        self.calculations: list[Calculation] = []

    def feed(self, token: str) -> str:
        self._buffer += token
        out: list[str] = []
        while self._buffer:
            start = self._buffer.find(_OPEN)
            if start < 0:
                keep = 1 if self._buffer.endswith("{") else 0  # maybe half of an opening marker
                cut = len(self._buffer) - keep
                out.append(self._buffer[:cut])
                self._buffer = self._buffer[cut:]
                break
            out.append(self._buffer[:start])
            self._buffer = self._buffer[start:]
            end = self._buffer.find(_CLOSE)
            if end < 0:
                if len(self._buffer) > _MAX_MARKER_CHARS:  # never closed: do not hold the answer hostage
                    out.append(self._compute(self._buffer[:_MAX_MARKER_CHARS]))
                    self._buffer = self._buffer[_MAX_MARKER_CHARS:]
                    continue
                break
            marker = self._buffer[: end + len(_CLOSE)]
            self._buffer = self._buffer[end + len(_CLOSE):]
            out.append(self._compute(marker))
        return "".join(out)

    def finish(self) -> str:
        rest, self._buffer = self._buffer, ""
        return self._compute(rest) if rest.startswith(_OPEN) else rest

    def _compute(self, marker: str) -> str:
        calc = run_marker(marker)
        self.calculations.append(calc)
        return calc.text
