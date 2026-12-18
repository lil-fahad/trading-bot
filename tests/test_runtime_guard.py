import math

import pytest

from runtime_guard.supervisor import (
    MAX_RESTARTS,
    RestartPolicy,
    validate_environment,
    supervise,
    acquire_instance_lock,
)


TOKEN = "123456789:" + ("A" * 35)


def test_preflight_rejects_missing_telegram_credentials(tmp_path):
    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN"):
        validate_environment({}, tmp_path)


@pytest.mark.parametrize("chat_id", ["0", "-1", "+12345", "not-a-number", str(2**53)])
def test_preflight_rejects_invalid_owner_chat_id(tmp_path, chat_id):
    env = {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_OWNER_CHAT_ID": chat_id}
    with pytest.raises(ValueError, match="TELEGRAM_OWNER_CHAT_ID"):
        validate_environment(env, tmp_path)


def test_preflight_accepts_valid_owner_and_writable_data_dir(tmp_path):
    env = {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_OWNER_CHAT_ID": "12345"}
    validate_environment(env, tmp_path)


def test_supervisor_restarts_with_bounded_exponential_backoff():
    exits = iter([1, 2, 0])
    calls = []
    delays = []
    alerts = []

    class FakeProcess:
        def __init__(self, command, **kwargs):
            calls.append(command)
            self.returncode = next(exits)

        def wait(self):
            return self.returncode

    result = supervise(
        ["python", "-m", "telegram_bridge.worker"],
        {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_OWNER_CHAT_ID": "12345"},
        policy=RestartPolicy(max_restarts=3, base_delay_seconds=2, max_delay_seconds=10),
        process_factory=FakeProcess,
        sleeper=delays.append,
        notifier=lambda env, message: alerts.append(message),
    )

    assert result == 0
    assert len(calls) == 3
    assert delays == [2, 4]
    assert len(alerts) == 2


def test_supervisor_stops_after_restart_budget_is_exhausted():
    calls = []
    delays = []

    class CrashingProcess:
        def __init__(self, command, **kwargs):
            calls.append(command)
            self.returncode = 17

        def wait(self):
            return self.returncode

    result = supervise(
        ["python", "-m", "telegram_bridge.worker"],
        {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_OWNER_CHAT_ID": "12345"},
        policy=RestartPolicy(max_restarts=2, base_delay_seconds=1, max_delay_seconds=5),
        process_factory=CrashingProcess,
        sleeper=delays.append,
        notifier=lambda env, message: None,
    )

    assert result == 17
    assert len(calls) == 3
    assert delays == [1, 2]


def test_restart_policy_rejects_unbounded_or_invalid_values():
    with pytest.raises(ValueError):
        RestartPolicy(max_restarts=-1)
    with pytest.raises(ValueError):
        RestartPolicy(base_delay_seconds=0)
    assert MAX_RESTARTS == 3

@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_restart_policy_rejects_non_finite_delays(value):
    with pytest.raises(ValueError):
        RestartPolicy(base_delay_seconds=value)
    with pytest.raises(ValueError):
        RestartPolicy(max_delay_seconds=value)


def test_notification_failure_does_not_break_worker_recovery():
    exits = iter([9, 0])

    class FakeProcess:
        def __init__(self, command, **kwargs):
            self.returncode = next(exits)

        def wait(self):
            return self.returncode

    result = supervise(
        ["python", "-m", "telegram_bridge.worker"],
        {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_OWNER_CHAT_ID": "12345"},
        policy=RestartPolicy(max_restarts=1, base_delay_seconds=1, max_delay_seconds=1),
        process_factory=FakeProcess,
        sleeper=lambda _: None,
        notifier=lambda *_: (_ for _ in ()).throw(RuntimeError("telegram unavailable")),
    )
    assert result == 0

def test_preflight_rejects_missing_persistent_directory(tmp_path):
    env = {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_OWNER_CHAT_ID": "12345"}
    with pytest.raises(ValueError, match="Persistent data directory"):
        validate_environment(env, tmp_path / "missing")


def test_sigterm_is_forwarded_and_does_not_restart_worker(monkeypatch):
    import signal
    import runtime_guard.supervisor as supervisor_module

    handlers = {}
    forwarded = []

    monkeypatch.setattr(supervisor_module.signal, "getsignal", lambda sig: None)
    monkeypatch.setattr(
        supervisor_module.signal,
        "signal",
        lambda sig, handler: handlers.__setitem__(sig, handler),
    )

    class FakeProcess:
        returncode = -signal.SIGTERM

        def wait(self):
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            return self.returncode

        def poll(self):
            return None

        def send_signal(self, sig):
            forwarded.append(sig)

    calls = []
    result = supervise(
        ["python", "-m", "telegram_bridge.worker"],
        {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_OWNER_CHAT_ID": "12345"},
        process_factory=lambda *args, **kwargs: (calls.append(args) or FakeProcess()),
        sleeper=lambda _: pytest.fail("shutdown must not restart the worker"),
        notifier=lambda *_: pytest.fail("intentional shutdown must not alert"),
    )

    assert result == 128 + signal.SIGTERM
    assert forwarded == [signal.SIGTERM]
    assert len(calls) == 1


def test_instance_lock_rejects_duplicate_worker_on_shared_data_volume(tmp_path):
    first = acquire_instance_lock(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="Another Telegram worker"):
            acquire_instance_lock(tmp_path)
    finally:
        first.close()

    second = acquire_instance_lock(tmp_path)
    second.close()


def test_supervisor_notifies_on_health_degradation_and_recovery():
    import subprocess

    outcomes = iter([("storage_low",), ()])
    alerts = []

    class MonitoredProcess:
        def __init__(self):
            self.waits = 0

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("worker", timeout)
            return 0

    result = supervise(
        ["python", "-m", "telegram_bridge.worker"],
        {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_OWNER_CHAT_ID": "12345"},
        process_factory=lambda *args, **kwargs: MonitoredProcess(),
        sleeper=lambda _: None,
        notifier=lambda env, message: alerts.append(message),
        healthcheck=lambda: next(outcomes),
        health_interval_seconds=5,
    )

    assert result == 0
    assert len(alerts) == 2
    assert "storage_low" in alerts[0]
    assert "تم حل الخلل" in alerts[1]


def test_supervisor_rejects_unsafe_health_interval():
    with pytest.raises(ValueError, match="health_interval_seconds"):
        supervise(
            ["python", "-m", "telegram_bridge.worker"],
            {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_OWNER_CHAT_ID": "12345"},
            process_factory=lambda *args, **kwargs: None,
            health_interval_seconds=0,
        )


def test_supervisor_confirms_worker_recovery_after_restart():
    exits = iter([9, 0])
    alerts = []

    class FakeProcess:
        def wait(self, timeout=None):
            return next(exits)

    result = supervise(
        ["python", "-m", "telegram_bridge.worker"],
        {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_OWNER_CHAT_ID": "12345"},
        policy=RestartPolicy(max_restarts=1, base_delay_seconds=1, max_delay_seconds=1),
        process_factory=lambda *args, **kwargs: FakeProcess(),
        sleeper=lambda _: None,
        notifier=lambda env, message: alerts.append(message),
        healthcheck=lambda: (),
        health_interval_seconds=5,
    )
    assert result == 0
    assert any("تمت إعادة تشغيل العامل بنجاح" in message for message in alerts)
