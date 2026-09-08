"""
Telegram delivery guard: the circuit breaker, the send floor, and the fact that
the bot token never reaches a log line.

The behaviour under test is a real incident: a dead token produced one 401 per
trade, roughly one per second without end, and every failure line printed the
request URL — which embeds the token.
"""
from __future__ import annotations

import asyncio
import logging

import pytest

from agents import telegram_notifier as tg


class FakeResponse:
    def __init__(self, status_code: int, payload: dict, headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = str(payload)

    def json(self) -> dict:
        return self._payload


def ok_response() -> FakeResponse:
    return FakeResponse(200, {"ok": True, "result": {}})


def err_response(status: int, description: str = "Unauthorized",
                 retry_after: float | None = None) -> FakeResponse:
    payload = {"ok": False, "error_code": status, "description": description}
    if retry_after is not None:
        payload["parameters"] = {"retry_after": retry_after}
    return FakeResponse(status, payload)


@pytest.fixture(autouse=True)
def creds_and_fresh_circuit(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:FAKE-TOKEN-FOR-TESTS")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")
    monkeypatch.setattr(tg, "_circuit", tg._Circuit())
    # Keep the pacing floor out of the way except where it is the thing tested.
    monkeypatch.setattr(tg, "_MIN_SEND_INTERVAL_SEC", 0.0)
    yield


# ── The breaker ───────────────────────────────────────────────────────────────

def test_a_401_blocks_further_sends_immediately():
    """A bad token cannot be fixed by retrying, so stop trying."""
    tg._handle_response(err_response(401), "sendPhoto")
    assert tg._circuit.is_open()
    assert tg._circuit.remaining() > 60      # much longer than a minute


def test_a_403_blocks_too():
    tg._handle_response(err_response(403, "Forbidden: bot was blocked"), "sendMessage")
    assert tg._circuit.is_open()


def test_guard_refuses_while_blocked_and_counts_what_it_suppressed():
    tg._handle_response(err_response(401), "sendPhoto")
    for _ in range(8):
        assert asyncio.run(tg._guard()) is False
    assert tg._circuit.suppressed == 8


def test_thirty_six_closed_trades_produce_one_failed_call_not_thirty_six():
    """The incident: one 401 per replayed trade, in a row."""
    calls = {"n": 0}

    async def scenario():
        for _ in range(36):
            if await tg._guard():
                calls["n"] += 1
                tg._handle_response(err_response(401), "sendPhoto")

    asyncio.run(scenario())
    assert calls["n"] == 1
    assert tg._circuit.suppressed == 35


def test_429_honours_the_retry_after_telegram_supplies():
    tg._handle_response(err_response(429, "Too Many Requests", retry_after=42.0),
                        "sendMessage")
    assert tg._circuit.is_open()
    assert 40 < tg._circuit.remaining() <= 42


def test_retry_after_falls_back_to_the_header():
    resp = FakeResponse(429, {"ok": False, "error_code": 429},
                        headers={"Retry-After": "7"})
    assert tg._retry_after(resp) == pytest.approx(7.0)


def test_transient_failures_need_several_before_pausing():
    """A single blip should not silence notifications."""
    for i in range(1, tg._FAILURES_BEFORE_PAUSE):
        tg._handle_response(err_response(500, "Bad Gateway"), "sendMessage")
        assert not tg._circuit.is_open(), f"paused after only {i} failure(s)"
    tg._handle_response(err_response(500, "Bad Gateway"), "sendMessage")
    assert tg._circuit.is_open()


def test_backoff_is_capped():
    for _ in range(30):
        tg._handle_response(err_response(500), "sendMessage")
    assert tg._circuit.remaining() <= tg._MAX_BACKOFF_SEC


def test_success_clears_the_breaker_and_the_counters():
    tg._handle_response(err_response(500), "sendMessage")
    tg._handle_response(err_response(500), "sendMessage")
    tg._handle_response(ok_response(), "sendMessage")
    assert not tg._circuit.is_open()
    assert tg._circuit.consecutive_failures == 0
    assert tg._circuit.suppressed == 0


def test_reset_circuit_reopens_delivery():
    tg._handle_response(err_response(401), "sendPhoto")
    assert tg._circuit.is_open()
    tg.reset_circuit()
    assert not tg._circuit.is_open()
    assert asyncio.run(tg._guard()) is True


# ── Pacing ────────────────────────────────────────────────────────────────────

def test_guard_paces_consecutive_sends(monkeypatch):
    """Telegram allows about one message per second to a single chat."""
    monkeypatch.setattr(tg, "_MIN_SEND_INTERVAL_SEC", 0.05)
    slept: list[float] = []

    async def fake_sleep(s):
        slept.append(s)

    monkeypatch.setattr(tg.asyncio, "sleep", fake_sleep)

    async def scenario():
        await tg._guard()
        await tg._guard()

    asyncio.run(scenario())
    assert slept and slept[-1] > 0


# ── Missing credentials ───────────────────────────────────────────────────────

def test_guard_is_false_without_a_token(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setattr(tg, "_load_persisted_chat_id", lambda: "")
    assert asyncio.run(tg._guard()) is False


def test_guard_is_false_without_a_chat_id(monkeypatch):
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setattr(tg, "_load_persisted_chat_id", lambda: "")
    assert asyncio.run(tg._guard()) is False


def test_missing_credentials_do_not_trip_the_breaker(monkeypatch):
    """Not configured is not the same as failing; nothing to back off from."""
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setattr(tg, "_load_persisted_chat_id", lambda: "")
    asyncio.run(tg._guard())
    assert tg._circuit.consecutive_failures == 0


# ── The token must never be logged ────────────────────────────────────────────

def test_failure_logs_do_not_contain_the_token(caplog):
    caplog.set_level(logging.DEBUG)
    tg._handle_response(err_response(401), "sendPhoto")
    blob = "\n".join(r.getMessage() for r in caplog.records)
    assert "FAKE-TOKEN-FOR-TESTS" not in blob
    assert "api.telegram.org" not in blob
    assert "401" in blob                      # the useful part is still there


def test_httpx_url_logging_is_suppressed():
    """
    httpx logs the full request URL at INFO, and the URL embeds the token. That
    is how the credential appeared on every failure line.
    """
    assert logging.getLogger("httpx").level >= logging.WARNING


# ── Observability ─────────────────────────────────────────────────────────────

def test_circuit_status_reports_the_pause_and_the_reason():
    tg._handle_response(err_response(401), "sendPhoto")
    st = tg.circuit_status()
    assert st["paused"] is True
    assert st["resumes_in_sec"] > 0
    assert "TELEGRAM_BOT_TOKEN" in st["reason"]
    assert st["consecutive_failures"] == 1


def test_circuit_status_is_quiet_when_healthy():
    st = tg.circuit_status()
    assert st == {"paused": False, "resumes_in_sec": 0,
                  "consecutive_failures": 0, "suppressed": 0, "reason": ""}


# ── chat_id persistence ───────────────────────────────────────────────────────

def test_chat_id_is_persisted_outside_the_env_file(tmp_path, monkeypatch):
    """
    The old code rewrote .env in place, and only if a TELEGRAM_CHAT_ID= line
    already existed — otherwise the value was silently lost.
    """
    monkeypatch.chdir(tmp_path)
    fake_root = tmp_path / "agents"
    fake_root.mkdir()
    monkeypatch.setattr(tg, "__file__", str(fake_root / "telegram_notifier.py"))

    tg._persist_chat_id("424242")
    assert (tmp_path / "runtime_state.json").exists()
    assert tg._load_persisted_chat_id() == "424242"

    tg._persist_chat_id("515151")             # overwrites, does not duplicate
    assert tg._load_persisted_chat_id() == "515151"


def test_persist_failure_is_logged_not_swallowed(monkeypatch, caplog):
    monkeypatch.setattr(tg, "__file__", "/nonexistent-dir/agents/telegram_notifier.py")
    caplog.set_level(logging.WARNING)
    tg._persist_chat_id("1")                  # must not raise
    assert any("persist chat_id" in r.getMessage() for r in caplog.records)


def test_load_returns_empty_when_no_state_file(monkeypatch, tmp_path):
    monkeypatch.setattr(tg, "__file__", str(tmp_path / "agents" / "x.py"))
    assert tg._load_persisted_chat_id() == ""
