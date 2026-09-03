"""
Containment for transpiled Pine Script — the layer that assumes nothing about
the source.

``agents.pine_executor`` translates Pine into Python and then runs it. That last
step used to be a bare ``exec(compile(py_code, "<pine>", "exec"), ns)`` against a
namespace that never set ``__builtins__``, and CPython fills that gap with the
*real* builtins. Any string reaching the executor was therefore arbitrary code
with ``open``, ``__import__`` and ``eval`` in scope; the HTTP endpoint in front
of it was unauthenticated. This module exists to make the execution step safe on
its own terms, so that neither the endpoint's reachability nor the transpiler's
vocabulary is load-bearing for security.

Three independent layers, because none of them is sufficient alone:

1. **A static gate** (:func:`compile_restricted`). The transpiler emits a small,
   known Python subset: assignments, arithmetic, comparisons, calls, ``if`` /
   ``for`` / ``while``, ``def``, subscripts, comprehensions and f-strings. Every
   other node type is rejected — ``import``, ``class``, ``try``, ``raise``,
   ``with``, ``del``, ``global``, ``assert``, ``:=``, ``yield``, ``await`` and
   ``match`` included — and rejection is by *default*, so a node type added by a
   future Python release is refused until someone allow-lists it deliberately.
   Names are checked too: the denied set below, plus anything that starts and
   ends with ``__``. That last rule is what kills the standard escape chain
   ``().__class__.__bases__[0].__subclasses__()`` without needing to enumerate
   its variants. The transpiler's own helpers (``__entry``, ``__array_new``,
   ``__str_ts`` …) start with ``__`` but never end with it, so the rule costs no
   functionality — :mod:`tests.test_pine_sandbox` asserts that invariant against
   the live namespace rather than trusting this comment.

2. **A minimal namespace** (:func:`harden_namespace`). ``__builtins__`` becomes
   the curated value-level mapping :data:`SAFE_BUILTINS` — no ``open``, no
   ``eval``, no ``getattr``, no ``type``, no ``__import__`` — and the ``np`` and
   ``math`` modules are replaced by numeric façades exposing only the functions
   the transpiler actually emits. That second part matters more than it looks:
   ``np.load`` deserialises pickles (arbitrary code), ``np.save`` and
   ``ndarray.tofile`` write files, and ``ndarray.ctypes`` hands out raw
   addresses. Those live behind names with no leading underscore, so an
   attribute filter alone would wave them through.

3. **Limits** (:data:`MAX_SOURCE_CHARS`, :data:`MAX_AST_NODES`,
   :func:`run_restricted`'s deadline). A ``while true`` in Pine transpiles to a
   real Python loop, and a static gate has nothing to say about it. The deadline
   is enforced with :func:`sys.settrace`, the only portable way to interrupt
   pure-Python execution in-process.

Known limitations, stated because they bound the guarantee:

* The deadline fires between Python bytecode lines. A single vectorised call
  (``ta.sma`` over ten million bars) runs in C and cannot be interrupted; the
  deadline is checked when control returns. Bar count is bounded by the candle
  store, not by this module.
* ``sys.settrace`` is process-global and per-thread. :func:`run_restricted`
  saves and restores whatever tracer was installed, but a profiler or coverage
  tool attached to the calling thread is suspended for the duration of the exec.
* Memory is not capped. ``MAX_ARRAY_ELEMENTS`` bounds the one allocation the
  Pine surface exposes directly (``array.new``), but a pathological chain of
  vectorised operations can still allocate freely. A hard cap needs a separate
  process, which is the next step if Pine ever runs untrusted-by-default input.
* This module contains execution. It does not authorise it. That is the
  endpoint's job — see ``api/routes.py`` and ``config.PINE_API_TOKEN``.
"""
from __future__ import annotations

import ast
import math
import sys
import time
from types import SimpleNamespace

import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
# Limits
# ══════════════════════════════════════════════════════════════════════════════

#: Longest transpiled program accepted. The largest real Pine script in this
#: repository is 103 lines; 100k characters is roughly a 2500-line script.
MAX_SOURCE_CHARS = 100_000

#: Node budget for the parsed program. Guards the auditor itself against a
#: source that parses into a pathological tree (deeply nested expressions cost
#: more to walk than to write).
MAX_AST_NODES = 100_000

#: Wall-clock budget for one execution, seconds. Overridable per call.
DEFAULT_TIMEOUT_S = 5.0

#: Trace events between deadline checks. Checking every line would double the
#: cost of the trace hook for no useful precision.
_DEADLINE_CHECK_EVERY = 64

#: Element ceiling for ``array.new`` / ``matrix.new``. Enforced by the executor's
#: helpers; lives here so the limit and its reason sit with the other limits.
MAX_ARRAY_ELEMENTS = 1_000_000


class PineSecurityError(Exception):
    """The program was refused before it ran. Carries the reason, not a trace."""


class PineTimeout(Exception):
    """The program exceeded its wall-clock budget and was interrupted."""


# ══════════════════════════════════════════════════════════════════════════════
# The namespace a program is allowed to see
# ══════════════════════════════════════════════════════════════════════════════

# Value-level builtins only: things that transform numbers, strings and
# sequences. Nothing here opens a file, imports a module, reflects on an object
# or manufactures a type.
#
# Deliberately absent, and why: ``__import__`` (imports), ``open`` (files),
# ``exec`` / ``eval`` / ``compile`` (code), ``globals`` / ``locals`` / ``vars`` /
# ``dir`` (namespace reflection), ``getattr`` / ``setattr`` / ``delattr`` /
# ``hasattr`` (dynamic attribute access defeats the static attribute gate),
# ``type`` / ``object`` / ``super`` / ``classmethod`` / ``staticmethod`` /
# ``property`` (type machinery, and ``type(x).__mro__`` is an escape),
# ``breakpoint`` (drops into pdb, which has ``!`` for arbitrary code),
# ``input`` (blocks the event loop forever — a denial of service with no
# timeout), ``memoryview`` / ``bytearray`` / ``bytes`` (raw memory),
# ``iter`` / ``next`` (only useful with generators, which are rejected),
# ``help`` / ``exit`` / ``quit`` / ``license`` (import machinery behind a
# friendly name), and ``sum`` — the executor binds that name to Pine's
# running-total ``ta.sum``, and letting the builtin leak in behind it would
# silently change what a script computes.
SAFE_BUILTINS: dict[str, object] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter,
    "float": float, "format": format, "frozenset": frozenset, "int": int,
    "len": len, "list": list, "map": map, "max": max, "min": min,
    "pow": pow, "print": print, "range": range, "repr": repr,
    "reversed": reversed, "round": round, "set": set, "slice": slice,
    "sorted": sorted, "str": str, "tuple": tuple, "zip": zip,
    "True": True, "False": False, "None": None,
}

# Names refused outright wherever they appear — as a variable, a function name,
# an argument name or an attribute. Two groups: the capability builtins (already
# absent from SAFE_BUILTINS; refusing the *name* means a script that reaches for
# one is rejected with a security error instead of a confusing NameError), and
# the module names that would matter if any of them ever became reachable.
DENIED_NAMES: frozenset[str] = frozenset({
    # capability builtins and reflection
    "__import__", "open", "exec", "eval", "compile", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "hasattr", "breakpoint", "input",
    "dir", "id", "hash", "type", "object", "super", "classmethod",
    "staticmethod", "property", "memoryview", "bytearray", "bytes",
    "callable", "iter", "next", "aiter", "anext", "help", "exit", "quit",
    "license", "credits", "copyright", "builtins", "__builtins__",
    # process, filesystem, network, serialisation, concurrency
    "os", "sys", "subprocess", "socket", "socketserver", "pathlib", "shutil",
    "requests", "ctypes", "cffi", "pickle", "cPickle", "marshal", "shelve",
    "dill", "joblib", "multiprocessing", "threading", "importlib", "imp",
    "runpy", "pty", "fcntl", "termios", "signal", "resource", "mmap",
    "tempfile", "glob", "fileinput", "io", "codecs", "gc", "inspect",
    "traceback", "atexit", "webbrowser", "platform", "sysconfig", "site",
    "urllib", "urllib2", "urllib3", "httplib", "http", "httpx", "aiohttp",
    "ftplib", "smtplib", "telnetlib", "paramiko", "asyncio", "concurrent",
    "selectors", "select", "ssl", "xmlrpc", "ptrace", "posix", "nt",
    # the executor's own private machinery, and pandas' pickle readers
    "pd", "pandas", "SimpleNamespace", "_Series",
})

# Attribute access is allowed only as ``root.name`` where ``root`` is one of
# these. Chains (``a.b.c``), attributes on anything that is not a bare name
# (``"".format``, ``f(x).y``, ``[].append``) and any attribute starting with an
# underscore are refused, which is what closes the dunder-walk escapes.
#
# ``np`` and ``math`` are modules, so they get explicit allow-sets. ``ta`` and
# ``strategy`` are objects the executor builds itself — a ``SimpleNamespace`` of
# indicator functions and an instance whose entire class body is six numbers —
# so ``None`` means "any attribute without a leading underscore", which can only
# resolve to something the executor put there or to an ``AttributeError``.
#
# ``str`` is deliberately absent even though the executor binds it: the
# ``str.format`` mini-language traverses attributes on its arguments
# (``"{0.__class__}"``), which is the one documented way to read the object model
# without putting an ``Attribute`` node in the tree. Pine's own ``str.*``
# functions are rewritten to helpers by the transpiler, so the only casualties
# are ``str.split`` / ``startswith`` / ``endswith``, which used to work by
# accident because Python's ``str`` happens to have methods of the same name.
_NP_ALLOWED = frozenset({
    "abs", "ceil", "cos", "exp", "floor", "log", "log10", "maximum", "minimum",
    "power", "round", "select", "sign", "sin", "sqrt", "tan", "where",
})
_MATH_ALLOWED = frozenset({
    "acos", "asin", "atan", "atan2", "ceil", "cos", "cosh", "degrees", "e",
    "exp", "fabs", "floor", "fmod", "hypot", "inf", "isfinite", "isinf",
    "isnan", "log", "log10", "log2", "nan", "pi", "pow", "radians", "sin",
    "sinh", "sqrt", "tan", "tanh", "tau", "trunc",
})
ATTR_ROOTS: dict[str, frozenset[str] | None] = {
    "np": _NP_ALLOWED,
    "math": _MATH_ALLOWED,
    "ta": None,
    "strategy": None,
}


# ══════════════════════════════════════════════════════════════════════════════
# The static gate
# ══════════════════════════════════════════════════════════════════════════════

# Allow-listed by class *name* rather than by class object: the set is then
# stable across Python versions that rename or add node types, and an unknown
# node is refused rather than silently walked. This is the whole grammar the
# transpiler emits (see ``_pine_to_python``), plus the handful of forms a
# hand-written Pine script can reach through it.
ALLOWED_NODES: frozenset[str] = frozenset({
    # module and statements
    "Module", "Expr", "Assign", "AugAssign", "Pass",
    "If", "For", "While", "Break", "Continue",
    "FunctionDef", "arguments", "arg", "Return",
    # expressions
    "Name", "Load", "Store", "Constant", "Attribute", "Call", "keyword",
    "BinOp", "UnaryOp", "BoolOp", "Compare", "IfExp", "Lambda",
    "Subscript", "Slice", "Tuple", "List", "Dict", "Set",
    "ListComp", "SetComp", "DictComp", "GeneratorExp", "comprehension",
    "JoinedStr", "FormattedValue",
    # operators
    "Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow",
    "LShift", "RShift", "BitOr", "BitAnd", "BitXor",
    "UAdd", "USub", "Not", "Invert", "And", "Or",
    "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE", "In", "NotIn", "Is", "IsNot",
})

# Refused with a specific message rather than the generic one, because these are
# the constructs someone reaches for on purpose.
_NODE_REASON: dict[str, str] = {
    "Import":          "import statements are not allowed",
    "ImportFrom":      "import statements are not allowed",
    "alias":           "import statements are not allowed",
    "ClassDef":        "class definitions are not allowed",
    "Try":             "try/except is not allowed (it can swallow the sandbox's own errors)",
    "TryStar":         "try/except is not allowed",
    "ExceptHandler":   "try/except is not allowed",
    "Raise":           "raise is not allowed",
    "With":            "with is not allowed",
    "AsyncWith":       "with is not allowed",
    "Delete":          "del is not allowed",
    "Assert":          "assert is not allowed",
    "Global":          "global is not allowed",
    "Nonlocal":        "nonlocal is not allowed",
    "NamedExpr":       "the walrus operator is not allowed",
    "Starred":         "argument unpacking is not allowed",
    "Yield":           "generators are not allowed",
    "YieldFrom":       "generators are not allowed",
    "Await":           "async code is not allowed",
    "AsyncFunctionDef": "async code is not allowed",
    "AsyncFor":        "async code is not allowed",
    "MatMult":         "the @ operator is not allowed",
    "Match":           "match statements are not allowed",
}


def _bad_name(name: str) -> str | None:
    """Why this identifier is refused, or ``None`` if it is fine."""
    if name in DENIED_NAMES:
        return f"the name {name!r} is not allowed"
    if name.startswith("__") and name.endswith("__"):
        # The transpiler's helpers are ``__entry``, ``__array_new`` and friends:
        # leading underscores, never trailing. Everything that is dunder on both
        # ends belongs to the object model, which is the escape route.
        return f"dunder names are not allowed ({name!r})"
    return None


class _Auditor(ast.NodeVisitor):
    """
    Walks the tree once and raises :class:`PineSecurityError` on the first
    refusal. One pass, no state: every rule is a property of a single node, so
    there is nothing to keep in sync between visits.
    """

    def generic_visit(self, node: ast.AST) -> None:
        kind = type(node).__name__
        if kind not in ALLOWED_NODES:
            reason = _NODE_REASON.get(kind, f"{kind} is not allowed")
            raise PineSecurityError(f"line {getattr(node, 'lineno', 0)}: {reason}")
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if (why := _bad_name(node.id)) is not None:
            raise PineSecurityError(f"line {node.lineno}: {why}")
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        if (why := _bad_name(node.arg)) is not None:
            raise PineSecurityError(f"line {node.lineno}: {why}")
        self.generic_visit(node)

    def visit_keyword(self, node: ast.keyword) -> None:
        if node.arg is not None and (why := _bad_name(node.arg)) is not None:
            raise PineSecurityError(f"keyword argument refused: {why}")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if (why := _bad_name(node.name)) is not None:
            raise PineSecurityError(f"line {node.lineno}: {why}")
        if node.decorator_list:
            raise PineSecurityError(f"line {node.lineno}: decorators are not allowed")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        line = getattr(node, "lineno", 0)
        if not isinstance(node.ctx, ast.Load):
            # Writing an attribute would mutate an object the executor shares
            # between runs; the numeric façades are rebuilt per execution, but
            # refusing the write is cheaper than relying on that.
            raise PineSecurityError(
                f"line {line}: assigning to an attribute is not allowed"
            )
        if node.attr.startswith("_"):
            raise PineSecurityError(
                f"line {line}: attribute {node.attr!r} is not allowed "
                "(underscore attributes reach the object model)"
            )
        if (why := _bad_name(node.attr)) is not None:
            raise PineSecurityError(f"line {line}: {why}")
        if not isinstance(node.value, ast.Name):
            raise PineSecurityError(
                f"line {line}: attribute access is only allowed directly on "
                f"{sorted(ATTR_ROOTS)}, not on an expression"
            )
        root = node.value.id
        if root not in ATTR_ROOTS:
            raise PineSecurityError(
                f"line {line}: {root}.{node.attr} is not allowed; attribute "
                f"access is limited to {sorted(ATTR_ROOTS)}"
            )
        allowed = ATTR_ROOTS[root]
        if allowed is not None and node.attr not in allowed:
            raise PineSecurityError(
                f"line {line}: {root}.{node.attr} is not allowed"
            )
        self.generic_visit(node)


def audit(tree: ast.AST) -> None:
    """Raise :class:`PineSecurityError` unless every node in ``tree`` is allowed."""
    _Auditor().visit(tree)


def compile_restricted(py_code: str, filename: str = "<pine>"):
    """
    Parse, audit and compile transpiled Pine.

    :class:`SyntaxError` is deliberately *not* caught: the transpiler produces
    invalid Python for constructs it cannot translate, and the executor reports
    that as a syntax error with a line number. Turning it into a security error
    would mislabel a translation bug as an attack.
    """
    if len(py_code) > MAX_SOURCE_CHARS:
        raise PineSecurityError(
            f"program is {len(py_code)} characters, limit is {MAX_SOURCE_CHARS}"
        )
    tree = ast.parse(py_code, filename=filename, mode="exec")
    nodes = sum(1 for _ in ast.walk(tree))
    if nodes > MAX_AST_NODES:
        raise PineSecurityError(
            f"program parses to {nodes} nodes, limit is {MAX_AST_NODES}"
        )
    audit(tree)
    return compile(tree, filename, "exec")


def numeric_facades() -> tuple[SimpleNamespace, SimpleNamespace]:
    """
    Stand-ins for ``np`` and ``math`` holding only pure numeric functions.

    Built fresh per execution so a program cannot leave anything behind for the
    next one. The names are exactly those the transpiler emits, plus the pure
    ``math`` functions a Pine script may reasonably call directly — nothing that
    touches files (``np.save``, ``np.load``), memory (``ndarray.ctypes``) or the
    import system (``np.testing`` pulls in ``pytest``).
    """
    np_ns = SimpleNamespace(**{n: getattr(np, n) for n in sorted(_NP_ALLOWED)})
    math_ns = SimpleNamespace(**{n: getattr(math, n) for n in sorted(_MATH_ALLOWED)
                                 if hasattr(math, n)})
    return np_ns, math_ns


def harden_namespace(ns: dict) -> dict:
    """
    Replace the dangerous parts of an executor namespace in place.

    Without this, ``exec`` against a namespace that has no ``__builtins__`` key
    gets the real builtins injected by CPython — the single most important line
    in this module is the assignment below.
    """
    ns["__builtins__"] = dict(SAFE_BUILTINS)
    np_ns, math_ns = numeric_facades()
    ns["np"] = np_ns
    ns["math"] = math_ns
    return ns


def _exec_with_deadline(code, ns: dict, timeout_s: float) -> None:
    """
    ``exec`` under a wall-clock deadline enforced by the trace hook.

    The tracer is installed for the duration and the previous one restored
    afterwards, including when the deadline itself raises — CPython clears the
    trace function when a tracer raises, so the restore has to be unconditional.
    """
    if timeout_s <= 0:
        exec(code, ns)
        return
    deadline = time.monotonic() + timeout_s
    ticks = [0]

    def _tracer(frame, event, arg):
        ticks[0] += 1
        if ticks[0] % _DEADLINE_CHECK_EVERY == 0 and time.monotonic() > deadline:
            raise PineTimeout(
                f"execution exceeded its {timeout_s:g}s budget and was stopped"
            )
        return _tracer

    previous = sys.gettrace()
    sys.settrace(_tracer)
    try:
        exec(code, ns)
    finally:
        sys.settrace(previous)


def run_restricted(py_code: str, ns: dict, timeout_s: float | None = None) -> None:
    """
    The one call site the executor needs: audit, harden, run under a deadline.

    Raises :class:`PineSecurityError` (refused before running),
    :class:`PineTimeout` (budget exhausted), :class:`SyntaxError` (the
    transpiler produced invalid Python) or whatever the program itself raises.
    """
    code = compile_restricted(py_code)
    harden_namespace(ns)
    _exec_with_deadline(code, ns,
                        DEFAULT_TIMEOUT_S if timeout_s is None else float(timeout_s))
