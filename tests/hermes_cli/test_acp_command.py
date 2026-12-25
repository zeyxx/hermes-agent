"""``/acp`` runtime override command and its registry wiring."""

from __future__ import annotations

from agent import acp_runtime
from gateway.session_commands import command_verdict
from hermes_cli.commands import resolve_command


def test_acp_command_is_registered_for_cli_and_gateway():
    from cli import HermesCLI
    from gateway.run import GatewayRunner

    command = resolve_command("acp")
    assert command is not None
    assert command.busy_policy == "dispatch"
    assert {"status", "mode", "thought", "reset"} <= set(command.subcommands)
    assert HermesCLI._slash_handler("acp") is not None
    assert "acp" in GatewayRunner._PLAIN_COMMANDS
    assert callable(getattr(GatewayRunner, "_handle_acp_command", None))
    assert command_verdict("acp") == "control"


def test_status_set_and_reset_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert "none" in acp_runtime.handle_command("status")
    assert acp_runtime.handle_command("") == acp_runtime.handle_command("status")

    assert "`plan`" in acp_runtime.handle_command("mode plan")
    assert "`xhigh`" in acp_runtime.handle_command("thought xhigh")
    assert acp_runtime.read_overrides() == {"mode": "plan", "thought_level": "xhigh"}
    assert acp_runtime.get_override("thought") == "xhigh"
    status = acp_runtime.handle_command("status")
    assert "mode: `plan`" in status and "thought_level: `xhigh`" in status

    assert "cleared" not in acp_runtime.handle_command("reset mode")
    assert acp_runtime.read_overrides() == {"thought_level": "xhigh"}
    assert "cleared" in acp_runtime.handle_command("reset")
    assert acp_runtime.read_overrides() == {}
    assert not acp_runtime.runtime_file().exists()


def test_invalid_arguments_do_not_write(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for args in ("mode", "mode plan extra", "thought", "mode bad/value", "reset nope", "unknown"):
        reply = acp_runtime.handle_command(args)
        assert "Usage:" in reply or "Invalid ACP" in reply
        assert acp_runtime.read_overrides() == {}
    assert not acp_runtime.runtime_file().exists()


def test_corrupt_override_file_degrades_to_no_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    acp_runtime.runtime_file().write_text("{not json", encoding="utf-8")
    assert acp_runtime.read_overrides() == {}
    assert "none" in acp_runtime.handle_command("status")
