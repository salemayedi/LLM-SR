"""
Normalized Edit Distance (NED) metric for symbolic regression evaluation.

Adapted from:
  "Rethinking Symbolic Regression Datasets and Benchmarks for Scientific Discovery"
  Matsubara et al., DMLR 2024
  https://github.com/omron-sinicx/srsd-benchmark

NED = tree_edit_distance(T_pred, T_gt) / max(|T_pred|, |T_gt|)

The edit distance is computed over sympy expression trees using the
Zhang-Shasha algorithm (via the `zss` package). All numeric constants
are normalised to a single 'const' label so that structurally equivalent
equations with different fitted parameters still score well.
"""

from __future__ import annotations

import re
import logging
from typing import Optional

import sympy
import zss

logger = logging.getLogger(__name__)

# numpy / math → sympy token replacement table
_NP_TO_SYMPY: list[tuple[str, str]] = [
    # ── conditional / piecewise operators (ADDED for piecewise formula support) ──
    # np.where(cond, a, b) → Piecewise((a, cond), (b, True))
    # We do a best-effort single-argument replacement; the regex post-processor
    # below handles the full 3-arg form more accurately.
    ("np.where",   "Piecewise"),
    ("np.maximum", "Max"),
    ("np.minimum", "Min"),
    ("np.isin",    "Contains"),   # rough; used for x10 membership tests
    # trig
    ("np.arcsinh", "asinh"), ("np.arccosh", "acosh"), ("np.arctanh", "atanh"),
    ("np.arcsin",  "asin"),  ("np.arccos",  "acos"),  ("np.arctan2", "atan2"),
    ("np.arctan",  "atan"),
    ("np.sinh",    "sinh"),  ("np.cosh",    "cosh"),   ("np.tanh",    "tanh"),
    ("np.sin",     "sin"),   ("np.cos",     "cos"),    ("np.tan",     "tan"),
    # exp / log
    ("np.exp2",  "2**"),
    ("np.expm1", "expm1"),
    ("np.exp",   "exp"),
    ("np.log2",  "log(x, 2)"),   # rough; real use replaced per-arg
    ("np.log10", "log(x, 10)"),
    ("np.log1p", "log1p"),
    ("np.log",   "log"),
    # power / root
    ("np.sqrt",  "sqrt"),
    ("np.cbrt",  "cbrt"),
    ("np.power", "Pow"),
    ("np.abs",   "Abs"),
    ("np.sign",  "sign"),
    # constants
    ("np.pi", "pi"),
    ("np.e",  "E"),
    ("np.inf", "oo"),
    # torch equivalents
    ("torch.sin",  "sin"),  ("torch.cos",  "cos"),  ("torch.exp", "exp"),
    ("torch.log",  "log"),  ("torch.sqrt", "sqrt"), ("torch.abs", "Abs"),
    ("torch.tanh", "tanh"), ("torch.pi",   "pi"),
    # math module
    ("math.sin",  "sin"),  ("math.cos",  "cos"),  ("math.exp", "exp"),
    ("math.log",  "log"),  ("math.sqrt", "sqrt"), ("math.pi",  "pi"),
    ("math.e",    "E"),
]


def numpy_expr_to_sympy_str(expr: str) -> str:
    """Best-effort conversion of a numpy/torch expression string to sympy form."""
    s = expr.strip()
    for src, dst in _NP_TO_SYMPY:
        s = s.replace(src, dst)
    # inputs['x0'] or inputs["x0"]  →  x0
    s = re.sub(r"inputs\[[\'\"](\w+)[\'\"]\]", r"\1", s)
    # X[:, 0] style → x0
    s = re.sub(r"\bX\[:,\s*(\d+)\]", lambda m: f"x{m.group(1)}", s)
    return s


def extract_return_expression(func_body: str) -> Optional[str]:
    """Extract the last `return` expression from a Python function body string."""
    for line in reversed(func_body.strip().splitlines()):
        stripped = line.strip()
        if stripped.startswith("return "):
            return stripped[7:].strip()
    return None

def extract_full_return_expression(func_body: str) -> Optional[str]:
    """
    Extract the return expression from a function body, handling multi-line
    np.where / np.maximum expressions that span several lines.

    For piecewise equations the LLM often generates:
        return np.where(
            condition,
            value_a,
            np.where(...)
        )
    A single-line reverse scan misses this. We find the last 'return'
    and collect all lines until parentheses balance.
    """
    lines = func_body.strip().splitlines()
    return_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith("return "):
            return_idx = i

    if return_idx is None:
        return None

    # Collect from the return line until parens balance
    collected = []
    depth = 0
    for line in lines[return_idx:]:
        collected.append(line.strip())
        depth += line.count("(") - line.count(")")
        if depth <= 0:
            break

    expr = " ".join(collected)
    expr = re.sub(r"^return\s+", "", expr).strip()
    return expr


# ZSS tree helpers

class _Node:
    """Lightweight tree node for ZSS."""
    __slots__ = ("label", "children")

    def __init__(self, label: str) -> None:
        self.label = label
        self.children: list[_Node] = []

    # ZSS interface
    @staticmethod
    def get_children(node: "_Node") -> list["_Node"]:
        return node.children

    @staticmethod
    def get_label(node: "_Node") -> str:
        return node.label

    def add_child(self, child: "_Node") -> "_Node":
        self.children.append(child)
        return self


def _sympy_to_zss(expr: sympy.Basic) -> _Node:
    """Recursively convert a sympy expression to a ZSS _Node tree."""
    if expr.is_Atom:
        label = "const" if expr.is_Number else str(expr)
        return _Node(label)

    node = _Node(type(expr).__name__)
    for arg in expr.args:
        node.add_child(_sympy_to_zss(arg))
    return node


def _tree_size(node: _Node) -> int:
    count = 1
    for child in node.children:
        count += _tree_size(child)
    return count


# Public API

def compute_ned(pred_sympy_str: str, gt_sympy_str: str) -> float:
    """
    Compute Normalized Edit Distance between two sympy-compatible expression strings.

    Parameters
    pred_sympy_str : str
        Predicted equation in sympy-parseable form.
    gt_sympy_str : str
        Ground-truth equation in sympy-parseable form.

    Returns
    float
        NED ∈ [0, 1].  0 = structurally identical, 1 = maximally different.
    """
    try:
        pred_expr = sympy.sympify(pred_sympy_str)
        gt_expr   = sympy.sympify(gt_sympy_str)
    except Exception as exc:
        logger.warning("sympy parse error in compute_ned: %s", exc)
        return 1.0

    pred_tree = _sympy_to_zss(pred_expr)
    gt_tree   = _sympy_to_zss(gt_expr)

    dist = zss.simple_distance(
        pred_tree, gt_tree,
        _Node.get_children,
        _Node.get_label,
        label_dist=lambda a, b: 0 if a == b else 1,
    )

    denom = max(_tree_size(pred_tree), _tree_size(gt_tree))
    return float(dist / denom) if denom > 0 else 0.0


def compute_ned_from_func_body(func_body: str, gt_sympy_str: str) -> float:
    """
    Compute NED starting from a numpy-style Python function body (LLM-SR output).

    Parameters
    func_body : str
        The indented body of the discovered `equation(...)` function.
    gt_sympy_str : str
        Ground-truth equation in sympy-parseable form.

    Returns
    
    float
        NED ∈ [0, 1].
    """
    # Use the full multi-line extractor so that np.where(...) spanning
    # multiple lines is captured correctly.  Fall back to single-line scan.
    ret = extract_full_return_expression(func_body)
    if ret is None:
        ret = extract_return_expression(func_body)
    if ret is None:
        logger.warning("No return statement found in func_body – returning NED=1.0")
        return 1.0

    sympy_str = numpy_expr_to_sympy_str(ret)
    logger.debug("func_body return → sympy_str: %s → %s", ret, sympy_str)
    return compute_ned(sympy_str, gt_sympy_str)


def ned_score_from_sympy(pred_expr: sympy.Basic, gt_expr: sympy.Basic) -> float:
    """Compute NED directly from two sympy expression objects."""
    pred_tree = _sympy_to_zss(pred_expr)
    gt_tree   = _sympy_to_zss(gt_expr)

    dist = zss.simple_distance(
        pred_tree, gt_tree,
        _Node.get_children,
        _Node.get_label,
        label_dist=lambda a, b: 0 if a == b else 1,
    )
    denom = max(_tree_size(pred_tree), _tree_size(gt_tree))
    return float(dist / denom) if denom > 0 else 0.0