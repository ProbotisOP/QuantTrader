"""
Pine execution containment — AUDIT.md F2.

``POST /api/pine/execute`` compiles and runs code that arrives in a request
body. Before this suite existed the executor called ``exec(compile(...), ns)``
against a namespace with no ``__builtins__`` key, which is the one case where
CPython injects the *real* builtins: every submitted script had ``open``,
``__import__`` and ``eval``. That is remote code execution, and the port being
bound to loopback did not stop it — any page the operator visited could POST to
127.0.0.1:8080 from their browser.

The containment is three independent layers, and this file tests each one on its
own as well as end to end, because a single-layer sandbox is one bug away from
nothing:

  layer 1  the AST gate     — ``pine_sandbox.compile_restricted`` refuses the
                              program before it is compiled
  layer 2  the namespace    — ``pine_sandbox.harden_namespace`` leaves nothing
                              dangerous reachable even for code that skipped
                              layer 1
  layer 3  the limits       — source size, node count, array elements and a
                              wall-clock deadline

Everything below is offline and inert. Nothing in this file opens a socket,
spawns a process or writes a file: the hostile inputs are *refused*, so the
payloads never run, and the two probes that must not be refused (the price
series named ``open``) read market data instead.
"""
from __future__ import annotations

import dataclasses
import sys
import time

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import config as config_module
from agents import pine_sandbox as sb
from agents.pine_executor import execute


# ══════════════════════════════════════════════════════════════════════════════
# Category 1 — permitted Pine
# ══════════════════════════════════════════════════════════════════════════════
#
# The corpus is deliberately not a happy-path smoke test: it covers every part
# of the language surface the containment could plausibly break — bare v4 names,
# ``open``, series offsets, user functions, ``math.*``, ``var``, ``for``, arrays,
# strings, multi-return TA and the plot family. "Do not break legitimate Pine
# functionality" is a requirement, so it needs assertions, not optimism.

PERMITTED: dict[str, str] = {
    "v5_ma_cross": """
//@version=5
indicator("MA cross", overlay=true)
length = input.int(20, "Length")
ma = ta.sma(close, length)
plot(ma, "MA", color=color.blue)
longCond = ta.crossover(close, ma)
shortCond = ta.crossunder(close, ma)
if longCond
    strategy.entry("L", strategy.long)
if shortCond
    strategy.entry("S", strategy.short)
""",
    "v4_bare_names": """
//@version=4
study("V4 bare", overlay=true)
r = rsi(close, 14)
a = atr(14)
h = highest(high, 20)
plot(r)
plot(a)
plot(h)
""",
    "ternary_lag_open": """
//@version=5
indicator("Ternary")
src = close > open ? high : low
prev = src[1]
delta = close - close[1]
body = math.abs(close - open)
plot(src)
plot(prev)
plot(delta)
plot(body)
""",
    "user_funcs_math": """
//@version=5
indicator("Funcs")
wider(x, y) => math.max(x, y) * 2.0
rooted(x) => math.sqrt(math.abs(x))
v = wider(high, low) + rooted(close - open)
plot(v)
plot(math.pi * ta.sma(close, 10))
plot(math.log10(close))
""",
    "var_and_for": """
//@version=5
indicator("Var and for")
var float total = 0.0
total := total + close
sm = 0.0
for i = 0 to 4
    sm := sm + close[i]
plot(total)
plot(sm / 5.0)
""",
    "stoch_switch_shapes": """
//@version=5
indicator("Switch", overlay=false)
mode = input.string("rsi", "Mode")
k = ta.stoch(close, high, low, 14)
sig = ta.sma(k, 3)
plot(k, "K", color=color.orange)
plot(sig, "D", color=color.aqua)
hline(80, "Upper")
hline(20, "Lower")
plotshape(ta.crossover(k, sig), title="X", location=location.belowbar, color=color.green)
alertcondition(ta.crossunder(k, sig), title="Down")
""",
    "strings_and_arrays": """
//@version=5
indicator("Strings")
arr = array.new_float(5, 0.0)
array.set(arr, 0, close[0])
array.push(arr, high[0])
n = array.size(arr)
lbl = str.tostring(n) + " slots"
plot(array.get(arr, 0))
plot(n)
""",
    "bands_and_atr": """
//@version=5
indicator("Bands", overlay=true)
[mid, upper, lower] = ta.bb(close, 20, 2.0)
plot(mid)
plot(upper)
plot(lower)
atrv = ta.atr(14)
plot(close + atrv)
plot(nz(ta.change(close), 0.0))
""",
}


@pytest.mark.parametrize("name", sorted(PERMITTED))
def test_permitted_pine_runs_without_error(name, ohlcv):
    """Every fixture in the corpus executes cleanly and plots something."""
    res = execute(PERMITTED[name], ohlcv)
    assert res["errors"] == [], f"{name}: {res['errors']}"
    assert res["plots"], f"{name} produced no plot series"
    # ``hline`` serialises as a level with no points, so require values from the
    # series plots and finiteness from every point that is emitted.
    series = [p for p in res["plots"] if p["style"] != "hline"]
    assert series, f"{name} produced only levels"
    assert any(p["data"] for p in series), f"{name} plotted no values"
    for plot in res["plots"]:
        assert all(np.isfinite(point["value"]) for point in plot["data"])


def test_permitted_strategy_still_produces_entries(ohlcv):
    """Containment must not silence ``strategy.entry`` — the point of the tool."""
    res = execute(PERMITTED["v5_ma_cross"], ohlcv)
    assert res["errors"] == []
    assert len(res["signals"]) > 5
    assert {s["action"] for s in res["signals"]} == {"LONG", "SHORT"}
    for sig in res["signals"]:
        assert sig["price"] > 0
        assert sig["label"] in ("L", "S")


def test_open_price_series_survives_the_denied_name(ohlcv):
    """
    ``open`` is a Pine series *and* a builtin the sandbox refuses by name.

    The transpiler renames the series to ``open_`` so both facts can hold at
    once. This pins the arithmetic to the dataframe, so a future change that
    breaks the rename fails here instead of silently plotting the wrong thing.
    """
    res = execute("//@version=5\nindicator('o')\nplot(close - open)\n", ohlcv)
    assert res["errors"] == []
    got = np.array([p["value"] for p in res["plots"][0]["data"]], dtype=float)
    want = (ohlcv["close"] - ohlcv["open"]).to_numpy(dtype=float)
    # The payload rounds to 6 decimals, so 1e-6 is the tightest honest bound.
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)


def test_numeric_namespaces_compute_real_values(ohlcv):
    """``math.*`` and the numpy-backed helpers reach the program as functions."""
    res = execute("//@version=5\nindicator('m')\n"
                  "plot(math.log10(close))\nplot(math.sqrt(volume))\n"
                  "plot(math.pi + 0.0 * close)\n", ohlcv)
    assert res["errors"] == []
    log10, sqrt, pi = (np.array([p["value"] for p in s["data"]], dtype=float)
                       for s in res["plots"])
    np.testing.assert_allclose(log10, np.log10(ohlcv["close"].to_numpy()), atol=1e-6)
    np.testing.assert_allclose(sqrt, np.sqrt(ohlcv["volume"].to_numpy()), atol=1e-6)
    np.testing.assert_allclose(pi, np.full(len(ohlcv), np.pi), atol=1e-6)


def test_transpiler_syntax_failure_is_not_reported_as_an_attack(ohlcv):
    """
    A translation bug must stay a syntax error.

    ``static/gc_stochrsi.pine`` uses a Pine ``for`` inside a user function, which
    this transpiler does not translate — a pre-existing bug, out of scope here.
    ``compile_restricted`` therefore lets ``SyntaxError`` through rather than
    relabelling it, so the message the user sees is unchanged.
    """
    with open("static/gc_stochrsi.pine", encoding="utf-8") as fh:
        res = execute(fh.read(), ohlcv)
    assert res["errors"] == ["Syntax error line 7: invalid syntax"]
    assert res["signals"] == [] and res["plots"] == []


# ══════════════════════════════════════════════════════════════════════════════
# Helpers for the hostile categories
# ══════════════════════════════════════════════════════════════════════════════

def _refusal(py_src: str) -> str:
    """
    Layer 1 alone: offer raw Python to the gate and return the refusal.

    Attacks are tested here as well as through Pine because the transpiler is
    not a security boundary — it rewrites names, so a payload that Pine spells
    one way arrives at ``compile_restricted`` spelled another. The gate has to
    hold for arbitrary Python, which is what the request body ultimately becomes.
    """
    with pytest.raises(sb.PineSecurityError) as exc:
        sb.compile_restricted(py_src)
    return str(exc.value)


def _pine_refused(pine_src: str, df) -> str:
    """End to end: the script is refused, nothing ran, nothing was plotted."""
    res = execute(pine_src, df)
    assert res["errors"], "hostile script was accepted"
    assert res["signals"] == [], "a refused script emitted signals"
    assert res["plots"] == [], "a refused script emitted plots"
    return res["errors"][0]


def _hardened_namespace_error(py_src: str) -> BaseException:
    """
    Layer 2 alone: compile with the *real* ``compile`` and run in the hardened
    namespace, which is what a bypass of layer 1 would look like.
    """
    ns = sb.harden_namespace({})
    with pytest.raises(BaseException) as exc:  # noqa: B017 - the type is the result
        exec(compile(py_src, "<layer2>", "exec"), ns)
    return exc.value


# ══════════════════════════════════════════════════════════════════════════════
# Category 2 — forbidden imports
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("pine", [
    "import os\nplot(close)\n",
    "from os import system\nplot(close)\n",
    "import numpy\nplot(close)\n",
    "from agents.pine_executor import execute\nplot(close)\n",
])
def test_import_statements_are_refused(pine, ohlcv):
    assert "import" in _pine_refused(pine, ohlcv)


@pytest.mark.parametrize("py_src", [
    "import os",
    "import os.path",
    "from os import system",
    "from numpy import load",
    "import importlib",
    "from . import anything",
])
def test_import_nodes_never_reach_the_compiler(py_src):
    assert "import statements are not allowed" in _refusal(py_src)


def test_dunder_import_is_refused_by_name(ohlcv):
    assert "__import__" in _pine_refused("m = __import__('os')\nplot(close)\n", ohlcv)
    assert "__import__" in _refusal("m = __import__('os')")


def test_import_machinery_is_absent_from_the_namespace():
    """Even without layer 1 there is nothing to import with."""
    assert isinstance(_hardened_namespace_error("m = __import__('os')"), NameError)
    ns = sb.harden_namespace({})
    assert "__import__" not in ns["__builtins__"]


# ══════════════════════════════════════════════════════════════════════════════
# Category 3 — forbidden builtins
# ══════════════════════════════════════════════════════════════════════════════

# The list the specification names, minus ``open``: the transpiler rewrites that
# identifier to the price series before the gate sees it (tested above and
# below), so it is checked at the Python level only.
DENIED_BY_SPEC = [
    "__import__", "exec", "eval", "compile", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "breakpoint", "input", "os", "sys",
    "subprocess", "socket", "pathlib", "shutil", "requests", "ctypes",
    "pickle", "multiprocessing", "threading",
]


@pytest.mark.parametrize("name", DENIED_BY_SPEC)
def test_denied_names_are_refused_from_pine(name, ohlcv):
    err = _pine_refused(f"probe = {name}\nplot(close)\n", ohlcv)
    assert f"the name '{name}' is not allowed" in err


@pytest.mark.parametrize("name", DENIED_BY_SPEC + ["open"])
def test_denied_names_are_refused_as_raw_python(name):
    assert f"the name '{name}' is not allowed" in _refusal(f"probe = {name}")
    assert f"the name '{name}' is not allowed" in _refusal(f"probe = {name}()")
    assert name in sb.DENIED_NAMES


@pytest.mark.parametrize("name", DENIED_BY_SPEC + ["open"])
def test_denied_names_are_refused_as_bindings(name):
    """
    Refused as a target too, not only as a value.

    ``getattr = something`` would otherwise define a harmless local while a
    reader of the gate assumed the name was unreachable.
    """
    assert _refusal(f"{name} = 1")
    assert _refusal(f"def f({name}):\n    return 1")
    assert _refusal(f"def {name}():\n    return 1")


@pytest.mark.parametrize("name", sorted(sb.SAFE_BUILTINS))
def test_permitted_builtins_are_not_capabilities(name):
    """Nothing in ``SAFE_BUILTINS`` is a denied name — the two tables agree."""
    assert name not in sb.DENIED_NAMES


def test_the_builtins_dict_is_replaced_not_extended():
    ns = sb.harden_namespace({})
    assert set(ns["__builtins__"]) == set(sb.SAFE_BUILTINS)
    for gone in ("open", "__import__", "eval", "exec", "compile", "getattr",
                 "type", "object", "dir", "vars", "globals", "memoryview"):
        assert gone not in ns["__builtins__"]


def test_sum_is_pine_sum_not_the_builtin(ohlcv):
    """
    ``sum`` is the reason the builtins table is curated rather than filtered.

    The executor binds ``sum`` to Pine's running total. If the real builtin were
    reachable it would shadow nothing and break nothing loudly — it would
    silently change what a script computes.
    """
    assert "sum" not in sb.SAFE_BUILTINS
    assert isinstance(_hardened_namespace_error("x = sum([1, 2, 3])"), NameError)
    res = execute("//@version=5\nindicator('s')\nplot(ta.sum(close, 5))\n", ohlcv)
    assert res["errors"] == []
    got = np.array([p["value"] for p in res["plots"][0]["data"]], dtype=float)
    want = np.convolve(ohlcv["close"].to_numpy(), np.ones(5), "valid")
    np.testing.assert_allclose(got[-len(want):], want, rtol=1e-9, atol=1e-4)


# ══════════════════════════════════════════════════════════════════════════════
# Category 4 — filesystem access
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("pine", [
    "fh = open('secret.txt')\nplot(close)\n",
    "pathlib.Path('x').read_text()\nplot(close)\n",
    "shutil.rmtree('.')\nplot(close)\n",
    "np.save('leak.npy', close)\nplot(close)\n",
    "d = np.load('anything.npy')\nplot(close)\n",
    "close.tofile('leak.bin')\nplot(close)\n",
])
def test_filesystem_reads_and_writes_are_refused(pine, ohlcv):
    _pine_refused(pine, ohlcv)


@pytest.mark.parametrize("py_src", [
    "open('secret.txt')",
    "open('evil.txt', 'w').write('x')",
    "np.save('leak.npy', [1])",
    "np.load('anything.npy')",
    "np.fromfile('x')",
    "np.memmap('x')",
    "close.tofile('leak.bin')",
    "close.dump('leak.pkl')",
    "pd.read_pickle('x')",
])
def test_no_file_touching_call_survives_the_gate(py_src):
    assert _refusal(py_src)


def test_the_numeric_facade_has_no_io_surface():
    """
    ``np`` in a program is a façade, not the module.

    Allow-listing ``np.<name>`` would still expose ``np.load`` (pickle, hence
    arbitrary code), ``np.save`` and ``ndarray.ctypes``. The gate refuses those
    names, and the namespace does not contain them either.
    """
    ns = sb.harden_namespace({"np": np})
    assert ns["np"] is not np
    for gone in ("load", "save", "savez", "fromfile", "memmap", "genfromtxt",
                 "loadtxt", "ctypeslib", "testing", "random", "__loader__"):
        assert not hasattr(ns["np"], gone), f"np facade still exposes {gone}"
    for kept in sorted(sb._NP_ALLOWED):
        assert callable(getattr(ns["np"], kept))


def test_the_math_facade_is_pure_numerics():
    """The ``math`` a program sees holds exactly the allow-listed names."""
    import math as real_math

    ns = sb.harden_namespace({})
    assert ns["math"] is not real_math
    assert ns["math"].pi == pytest.approx(real_math.pi, abs=1e-12)
    exposed = set(vars(ns["math"]))
    assert exposed <= set(sb._MATH_ALLOWED)
    assert {"sqrt", "log", "exp", "pi"} <= exposed
    for gone in ("__loader__", "__spec__", "__name__"):
        assert gone not in exposed


def test_facades_are_rebuilt_per_execution():
    """
    A program cannot leave anything behind for the next one.

    Attribute writes are refused by the gate, but the façades are fresh anyway —
    two independent defences against one program poisoning another's ``math``.
    """
    first, _ = sb.numeric_facades()
    second, _ = sb.numeric_facades()
    assert first is not second
    first.sqrt = None
    third, _ = sb.numeric_facades()
    assert third.sqrt is not None


# ══════════════════════════════════════════════════════════════════════════════
# Category 5 — subprocess access
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("pine", [
    "subprocess.Popen(['cmd'])\nplot(close)\n",
    "os.system('cmd')\nplot(close)\n",
    "os.popen('cmd')\nplot(close)\n",
    "multiprocessing.Process()\nplot(close)\n",
    "threading.Thread()\nplot(close)\n",
])
def test_process_spawning_is_refused(pine, ohlcv):
    _pine_refused(pine, ohlcv)


@pytest.mark.parametrize("py_src", [
    "subprocess.run(['cmd'])",
    "subprocess.check_output('cmd')",
    "os.system('cmd')",
    "os.execv('/bin/sh', [])",
    "os.fork()",
    "pty.spawn('/bin/sh')",
    "multiprocessing.Pool()",
    "threading.Thread(target=None).start()",
])
def test_no_process_call_survives_the_gate(py_src):
    assert _refusal(py_src)


def test_process_modules_are_absent_from_the_namespace():
    for probe in ("subprocess.run(['cmd'])", "os.system('cmd')",
                  "threading.Thread()"):
        assert isinstance(_hardened_namespace_error(probe), NameError)


# ══════════════════════════════════════════════════════════════════════════════
# Category 6 — environment access
# ══════════════════════════════════════════════════════════════════════════════
#
# The process holds live credentials in its environment (the Telegram bot token
# and chat id are read from os.getenv at send time), so "a submitted script can
# read the environment" and "a submitted script can exfiltrate the operator's
# credentials" are the same sentence.

def test_environment_variables_are_unreachable(monkeypatch, ohlcv):
    monkeypatch.setenv("QT_TEST_CANARY", "canary-must-not-escape")
    for pine in ("leak = os.environ\nplot(close)\n",
                 "leak = os.getenv('QT_TEST_CANARY')\nplot(close)\n",
                 "leak = sys.argv\nplot(close)\n"):
        _pine_refused(pine, ohlcv)
    for py_src in ("leak = os.environ['QT_TEST_CANARY']",
                   "leak = os.getenv('QT_TEST_CANARY')",
                   "leak = sys.modules['os'].environ"):
        assert _refusal(py_src)
        assert isinstance(_hardened_namespace_error(py_src), NameError)


def test_the_namespace_itself_cannot_be_enumerated(ohlcv):
    """
    No reflection over the executor's own locals.

    The namespace handed to a program holds the price arrays and every helper —
    ``globals()`` would be a map of the sandbox, and ``vars()``/``dir()`` the
    same by another name.
    """
    for pine in ("g = globals()\nplot(close)\n",
                 "g = locals()\nplot(close)\n",
                 "g = vars()\nplot(close)\n",
                 "g = __builtins__\nplot(close)\n"):
        _pine_refused(pine, ohlcv)
    assert isinstance(_hardened_namespace_error("g = globals()"), NameError)


def test_executor_namespace_exposes_no_dunder_helpers(monkeypatch, ohlcv):
    """
    Inspect the real namespace the executor builds.

    The transpiler's helpers are named ``__entry``, ``__array_new`` and so on —
    they start with a double underscore but never end with one, which is what
    lets the gate refuse ``__class__``-style names without refusing the
    machinery. This asserts that invariant against the live namespace rather
    than against a reading of the code.
    """
    from agents import pine_executor

    captured: dict = {}

    def _capture(py_code, ns, timeout_s=None):
        captured.update(ns)

    monkeypatch.setattr(pine_executor, "run_restricted", _capture)
    pine_executor.execute("//@version=5\nindicator('x')\nplot(close)\n", ohlcv)

    assert captured, "namespace was not captured"
    leaked = [k for k in captured if k.startswith("__") and k.endswith("__")]
    assert leaked == [], f"dunder names in the namespace: {leaked}"
    assert captured["sum"] is not sum
    assert isinstance(captured["open"], np.ndarray)
    assert captured["open"] is captured["open_"]
    for banned in ("os", "sys", "subprocess", "pd", "pickle", "socket"):
        assert banned not in captured


# ══════════════════════════════════════════════════════════════════════════════
# Category 7 — network access
# ══════════════════════════════════════════════════════════════════════════════
#
# Nothing here can reach the network even if the gate failed, because the names
# do not resolve — but the gate is what produces the useful message, and it is
# what stops a payload that would otherwise be assembled at runtime.

@pytest.mark.parametrize("pine", [
    "s = socket.socket()\nplot(close)\n",
    "r = requests.get('http://example.invalid')\nplot(close)\n",
    "r = requests.post('http://example.invalid', data=str.tostring(close[0]))\nplot(close)\n",
    "u = urllib.request.urlopen('http://example.invalid')\nplot(close)\n",
    "h = httpx.get('http://example.invalid')\nplot(close)\n",
    "smtplib.SMTP('example.invalid')\nplot(close)\n",
])
def test_outbound_network_calls_are_refused(pine, ohlcv):
    _pine_refused(pine, ohlcv)


@pytest.mark.parametrize("name", ["socket", "requests", "urllib", "httpx",
                                  "http", "ftplib", "smtplib", "asyncio",
                                  "ssl", "select", "selectors"])
def test_network_module_names_are_denied(name):
    assert name in sb.DENIED_NAMES
    assert _refusal(f"probe = {name}")
    assert isinstance(_hardened_namespace_error(f"probe = {name}"), NameError)


# ══════════════════════════════════════════════════════════════════════════════
# Category 8 — object escapes
# ══════════════════════════════════════════════════════════════════════════════
#
# The classic Python sandbox break needs no builtins at all: any object reaches
# the type system through ``__class__``, and ``object.__subclasses__()`` reaches
# every loaded class, several of which import modules. This is the category the
# AST gate exists for.

ESCAPES = {
    "class of a literal":      "c = ().__class__",
    "bases of a type":         "c = ().__class__.__bases__",
    "subclasses of object":    "c = ().__class__.__bases__[0].__subclasses__()",
    "mro walk":                "c = (1).__class__.__mro__",
    "function globals":        "def f():\n    return 1\ng = f.__globals__",
    "function code object":    "def f():\n    return 1\nc = f.__code__",
    "format mini language":    "s = '{0.__class__}'.format(1)",
    "format on a series":      "s = '{0.__class__.__mro__}'.format(close)",
    "series class":            "c = close.__class__",
    "series internals":        "b = close.base",
    "getattr traversal":       "c = getattr(close, '__class__')",
    "type constructor":        "t = type('X', (), {})",
    "object constructor":      "o = object()",
    "subscripted dunder":      "d = close.__dict__",
    "lambda hiding an import": "f = lambda: __import__('os')",
    "decorator hiding a call": "@print\ndef f():\n    return 1",
    "attribute write":         "math.pi = 3.0",
    "np attribute write":      "np.sqrt = None",
    "underscore attribute":    "x = ta._hidden",
    "chained attribute":       "x = np.random.rand",
    "try swallowing errors":   "try:\n    x = 1\nexcept Exception:\n    pass",
    "class definition":        "class Evil:\n    pass",
    "generator":               "def g():\n    yield 1",
    "with statement":          "with close as c:\n    pass",
    "walrus":                  "if (n := 1):\n    pass",
    "star unpack":             "f(*[1, 2])",
    "del":                     "del close",
    "assert":                  "assert False",
    "global":                  "def f():\n    global close",
    "async def":               "async def f():\n    return 1",
    "match":                   "match 1:\n    case 1:\n        pass",
}


@pytest.mark.parametrize("label", sorted(ESCAPES))
def test_object_model_escapes_are_refused(label):
    assert _refusal(ESCAPES[label]), label


@pytest.mark.parametrize("label", sorted(ESCAPES))
def test_object_model_escapes_are_refused_end_to_end(label, ohlcv):
    """
    The same payloads through the real endpoint path.

    ``str`` is deliberately not an attribute root, so ``'{}'.format`` cannot be
    spelled at all — the casualties are ``str.split``/``startswith``, which used
    to work by accident and are not part of Pine.
    """
    _pine_refused(ESCAPES[label] + "\nplot(close)\n", ohlcv)


def test_attribute_access_is_limited_to_the_translated_roots():
    """Only the four names the transpiler emits attributes on are roots."""
    assert set(sb.ATTR_ROOTS) == {"np", "math", "ta", "strategy"}
    assert "str" not in sb.ATTR_ROOTS
    assert _refusal("x = close.mean()")
    assert _refusal("x = 'abc'.upper()")
    assert _refusal("x = ta.sma(close, 2).mean()")


def test_layers_one_and_two_cover_different_escapes():
    """
    Honest statement of what each layer does, so neither is trusted alone.

    The namespace stops everything that needs a builtin. It does *not* stop the
    object-model walk, which needs nothing at all — that one is stopped by the
    gate. Enumerating classes is inert, so the check below is safe to run, and
    it is the reason "just filter the AST" and "just curate the builtins" are
    both wrong on their own.
    """
    ns = sb.harden_namespace({})
    exec(compile("c = ().__class__.__bases__[0].__subclasses__()", "<l2>", "exec"), ns)
    assert len(ns["c"]) > 10                       # layer 2 alone: reachable
    assert _refusal("c = ().__class__.__bases__[0].__subclasses__()")  # layer 1: not

    assert isinstance(_hardened_namespace_error("open('x', 'w')"), NameError)
    assert _refusal("open('x', 'w')")              # and layer 1 catches it too


def test_a_refused_program_leaves_no_trace(ohlcv):
    """A refusal is not a partial run: no plots, no signals, no state."""
    res = execute("//@version=5\nindicator('x')\nplot(ta.sma(close, 5))\n"
                  "leak = ().__class__\n", ohlcv)
    assert res["errors"] and "attribute" in res["errors"][0]
    assert res["plots"] == [] and res["signals"] == []


# ══════════════════════════════════════════════════════════════════════════════
# Layer 3 — limits and the wall-clock deadline
# ══════════════════════════════════════════════════════════════════════════════
#
# Containment that only blocks capability still lets a request body hang the
# event loop or exhaust memory, which for a single-process trading terminal
# means the price feed stops.

def test_oversized_source_is_refused_before_parsing():
    err = _refusal("x = 1\n" * 20_000)
    assert "characters" in err and str(sb.MAX_SOURCE_CHARS) in err


def test_node_explosion_is_refused_before_auditing():
    """Small text can still be a large tree, so the node count is capped too."""
    src = "f(b)\n" * 17_000
    assert len(src) < sb.MAX_SOURCE_CHARS
    err = _refusal(src)
    assert "nodes" in err and str(sb.MAX_AST_NODES) in err


def test_array_allocation_is_capped(ohlcv):
    """
    ``array.new_float(10**9)`` is a memory bomb, not a strategy.

    The deadline cannot interrupt a single allocation — it fires between
    bytecode lines — so the size is refused instead of the run being timed out.
    """
    res = execute(f"//@version=5\nindicator('a')\n"
                  f"arr = array.new_float({sb.MAX_ARRAY_ELEMENTS + 1}, 0.0)\n"
                  f"plot(close)\n", ohlcv)
    assert res["errors"] and str(sb.MAX_ARRAY_ELEMENTS) in res["errors"][0]

    res = execute(f"//@version=5\nindicator('m')\n"
                  f"m = matrix.new<float>(2000, {sb.MAX_ARRAY_ELEMENTS}, 0.0)\n"
                  f"plot(close)\n", ohlcv)
    assert res["errors"] and str(sb.MAX_ARRAY_ELEMENTS) in res["errors"][0]

    ok = execute("//@version=5\nindicator('a')\narr = array.new_float(10, 1.0)\n"
                 "plot(array.get(arr, 3) + close)\n", ohlcv)
    assert ok["errors"] == []


def test_infinite_loop_is_interrupted_by_the_deadline():
    """A pure-Python loop is stopped by the trace hook, not left to spin."""
    code = compile("while True:\n    x = 1\n", "<spin>", "exec")
    started = time.monotonic()
    with pytest.raises(sb.PineTimeout) as exc:
        sb._exec_with_deadline(code, {}, 0.25)
    elapsed = time.monotonic() - started
    assert 0.2 <= elapsed < 5.0, f"deadline took {elapsed:.2f}s"
    assert "budget" in str(exc.value)


def test_the_trace_hook_is_always_restored():
    """
    CPython clears the trace function when a tracer raises, so the restore has
    to be unconditional — otherwise one timed-out script disables the deadline
    for every later one.
    """
    before = sys.gettrace()
    with pytest.raises(sb.PineTimeout):
        sb._exec_with_deadline(compile("while True:\n    x = 1\n", "<s>", "exec"),
                               {}, 0.15)
    assert sys.gettrace() is before

    sb.run_restricted("x = 1\n", {}, timeout_s=1.0)
    assert sys.gettrace() is before


def test_pine_while_loop_times_out_end_to_end(ohlcv):
    res = execute("//@version=5\nindicator('spin')\nwhile true\n    x = 1\nplot(close)\n",
                  ohlcv, timeout_s=0.3)
    assert res["errors"] and res["errors"][0].startswith("Timeout:")
    assert res["plots"] == []


def test_a_zero_budget_disables_the_deadline_not_the_gate():
    """``timeout_s=0`` is the documented escape hatch for offline research."""
    ns: dict = {}
    sb.run_restricted("x = 1 + 1\n", ns, timeout_s=0)
    assert ns["x"] == 2
    with pytest.raises(sb.PineSecurityError):
        sb.run_restricted("import os\n", {}, timeout_s=0)


def test_default_budget_is_used_when_none_is_given(ohlcv):
    assert sb.DEFAULT_TIMEOUT_S > 0
    res = execute("//@version=5\nindicator('x')\nplot(ta.ema(close, 10))\n", ohlcv)
    assert res["errors"] == [] and res["plots"]


# ══════════════════════════════════════════════════════════════════════════════
# Categories 9 and 10 — the execution endpoint
# ══════════════════════════════════════════════════════════════════════════════
#
# Containment answers "what can a submitted program do". Authorisation answers
# "whose program is it". Both are needed: without a credential, any page the
# operator visits can POST to 127.0.0.1:8080 from their browser and reach the
# executor, and "the port is bound to loopback" does not stop that.
#
# The peer address is set by an ASGI wrapper because starlette 0.37's TestClient
# hard-codes ("testclient", 50000) — which is conveniently *not* loopback, so the
# default client already exercises the remote path.

class _StubStore:
    """Only what the Pine routes touch."""

    def __init__(self, df):
        self._df = df

    def knows(self, tf: str) -> bool:
        return tf in ("15m", "4h")

    def get_candles(self, tf: str):
        return self._df


def _as_peer(app, host: str):
    """Wrap an ASGI app so the socket reports ``host`` as the client."""
    async def wrapper(scope, receive, send):
        if scope["type"] == "http":
            scope = dict(scope, client=(host, 51000))
        await app(scope, receive, send)
    return wrapper


PINE_BODY = {"code": "//@version=5\nindicator('x')\nplot(ta.sma(close, 10))\n",
             "tf": "15m"}


@pytest.fixture
def pine_client(monkeypatch, ohlcv):
    """
    Build a client for one (bind address, configured token, peer) combination.

    ``attach_routes`` captures ``config.config`` when it is called, so the
    replacement has to be installed on the module first.
    """
    from api.routes import attach_routes

    def build(peer: str = "127.0.0.1", *, token: str = "",
              bind: str = "127.0.0.1") -> TestClient:
        cfg = dataclasses.replace(config_module.config,
                                  PINE_API_TOKEN=token, BIND_HOST=bind)
        monkeypatch.setattr(config_module, "config", cfg)
        app = FastAPI()
        attach_routes(app, _StubStore(ohlcv))
        return TestClient(_as_peer(app, peer))

    return build


# ── Category 9: unauthorized access ───────────────────────────────────────────

def test_execute_without_a_token_is_unauthorized(pine_client):
    res = pine_client().post("/api/pine/execute", json=PINE_BODY)
    assert res.status_code == 401
    assert "token" in res.json()["error"].lower()
    assert "plots" not in res.json()


def test_execute_with_a_wrong_token_is_unauthorized(pine_client):
    client = pine_client()
    for header in ({"Authorization": "Bearer wrong-token-value"},
                   {"Authorization": "Bearer "},
                   {"Authorization": "Basic abcdef"},
                   {"X-Pine-Token": "wrong-token-value"}):
        res = client.post("/api/pine/execute", json=PINE_BODY, headers=header)
        assert res.status_code == 401, header


def test_remote_caller_without_a_configured_token_is_refused(pine_client):
    """Fails closed: no fallback to the ephemeral token for anyone off-box."""
    res = pine_client("203.0.113.5").post("/api/pine/execute", json=PINE_BODY)
    assert res.status_code == 503
    assert "QT_PINE_API_TOKEN" in res.json()["error"]


def test_remote_caller_cannot_fetch_an_ephemeral_token(pine_client):
    res = pine_client("203.0.113.5").get("/api/pine/token")
    assert res.status_code == 403
    assert "local" in res.json()["error"].lower()


def test_token_endpoint_refuses_to_echo_a_configured_token(pine_client):
    """
    An operator-owned secret is never handed back over HTTP.

    The endpoint exists to bootstrap the bundled terminal on a laptop, not to
    distribute a credential the operator already has.
    """
    secret = "configured-token-abcdefghijklmnop"
    res = pine_client(token=secret).get("/api/pine/token")
    assert res.status_code == 403
    assert secret not in res.text


def test_non_loopback_bind_fails_closed_even_for_a_local_peer(pine_client):
    """
    ``QT_BIND_HOST=0.0.0.0`` — what the Docker image sets — refuses Pine until a
    token is configured, from every peer including this machine. The listener is
    public; a local peer proves nothing about who else can reach it.
    """
    client = pine_client("127.0.0.1", bind="0.0.0.0")
    assert client.post("/api/pine/execute", json=PINE_BODY).status_code == 503
    assert client.get("/api/pine/token").status_code == 403


def test_ephemeral_token_is_rejected_once_one_is_configured(pine_client):
    local = pine_client()
    ephemeral = local.get("/api/pine/token").json()["token"]
    configured = pine_client(token="configured-token-abcdefghijklmnop")
    res = configured.post("/api/pine/execute", json=PINE_BODY,
                          headers={"Authorization": f"Bearer {ephemeral}"})
    assert res.status_code == 401


# ── Category 10: authorized access ────────────────────────────────────────────

def test_local_caller_can_fetch_a_token_and_execute(pine_client):
    client = pine_client()
    token = client.get("/api/pine/token").json()["token"]
    assert len(token) >= 32

    res = client.post("/api/pine/execute", json=PINE_BODY,
                      headers={"Authorization": f"Bearer {token}"})
    assert res.status_code == 200
    payload = res.json()
    assert payload["errors"] == []
    assert payload["plots"] and payload["plots"][0]["data"]


def test_the_header_alternative_is_accepted(pine_client):
    client = pine_client()
    token = client.get("/api/pine/token").json()["token"]
    res = client.post("/api/pine/execute", json=PINE_BODY,
                      headers={"X-Pine-Token": token})
    assert res.status_code == 200 and res.json()["errors"] == []


def test_configured_token_authorizes_a_remote_caller(pine_client):
    secret = "configured-token-abcdefghijklmnop"
    res = pine_client("203.0.113.5", token=secret, bind="0.0.0.0").post(
        "/api/pine/execute", json=PINE_BODY,
        headers={"Authorization": f"Bearer {secret}"})
    assert res.status_code == 200 and res.json()["errors"] == []


def test_authorization_is_not_a_containment_bypass(pine_client):
    """
    An authorised caller is still contained.

    Being allowed to run Pine is not being allowed to run Python: the payload
    comes back as an error in a 200 response, which is how a legitimate user
    sees their own mistakes too.
    """
    client = pine_client()
    token = client.get("/api/pine/token").json()["token"]
    hostile = {"code": "//@version=5\nindicator('x')\nimport os\nplot(close)\n",
               "tf": "15m"}
    res = client.post("/api/pine/execute", json=hostile,
                      headers={"Authorization": f"Bearer {token}"})
    assert res.status_code == 200
    assert res.json()["errors"] and "import" in res.json()["errors"][0]
    assert res.json()["plots"] == []


def test_the_endpoint_passes_the_configured_budget(monkeypatch, pine_client):
    """The route's timeout is configuration, not a hard-coded literal."""
    import agents.pine_executor as pine_module

    seen: dict = {}

    def _fake_execute(code, df, timeout_s=None):
        seen["timeout_s"] = timeout_s
        return {"signals": [], "plots": [], "errors": []}

    monkeypatch.setattr(pine_module, "execute", _fake_execute)
    client = pine_client()
    token = client.get("/api/pine/token").json()["token"]
    client.post("/api/pine/execute", json=PINE_BODY,
                headers={"Authorization": f"Bearer {token}"})
    assert seen["timeout_s"] == config_module.config.PINE_TIMEOUT_SEC


# ── Configuration the protection depends on ───────────────────────────────────

def test_a_short_configured_token_is_rejected_at_startup():
    """A short token is worse than none: it looks like protection."""
    with pytest.raises(ValueError, match="16 characters"):
        dataclasses.replace(config_module.config, PINE_API_TOKEN="short")
    assert dataclasses.replace(config_module.config,
                               PINE_API_TOKEN="x" * 16).PINE_API_TOKEN


def test_bind_is_loopback_recognises_the_local_spellings():
    for host in ("127.0.0.1", "::1", "localhost"):
        assert dataclasses.replace(config_module.config,
                                   BIND_HOST=host).BIND_IS_LOOPBACK
    for host in ("0.0.0.0", "192.168.1.10", "::"):
        assert not dataclasses.replace(config_module.config,
                                       BIND_HOST=host).BIND_IS_LOOPBACK


def test_config_never_describes_the_token_value():
    cfg = dataclasses.replace(config_module.config,
                              PINE_API_TOKEN="configured-token-abcdefghijklmnop")
    described = cfg.describe()
    assert "configured-token" not in described
    assert "pine_auth=env" in described
    assert "pine_auth=ephemeral" in dataclasses.replace(
        config_module.config, PINE_API_TOKEN="").describe()


def test_cors_is_not_wildcarded():
    """
    A wildcard would hand the Pine token to any page the operator visits.

    Same-origin needs no CORS at all, so the middleware is only installed when
    QT_CORS_ORIGINS names an origin explicitly.
    """
    from fastapi.middleware.cors import CORSMiddleware

    import main

    assert config_module.config.CORS_ORIGINS == ()
    installed = [mw for mw in main.app.user_middleware if mw.cls is CORSMiddleware]
    assert installed == []
