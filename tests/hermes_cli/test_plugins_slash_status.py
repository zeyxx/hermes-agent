from hermes_cli import gateway_plugin_commands, plugins_cmd


def test_plugins_slash_command_matches_list_activation(monkeypatch, capsys, tmp_path):
    from hermes_cli.cli_loops_mixin import CLILoopsMixin

    root = tmp_path / "plugins"
    name = "status-fixture"
    plugin = root / name
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(f"name: {name}\nkind: model-provider\n", encoding="utf-8")
    monkeypatch.setattr(plugins_cmd, "_plugins_dir", lambda: root)
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins",
                        lambda: [(name, "1.0", "", "git", plugin, name)])
    monkeypatch.setattr(plugins_cmd, "_get_enabled_set", set)
    monkeypatch.setattr(plugins_cmd, "_get_disabled_set", set)
    monkeypatch.setattr(plugins_cmd, "_get_current_memory_provider", lambda: "")
    monkeypatch.setattr(gateway_plugin_commands, "loaded", lambda _self: {})

    host = CLILoopsMixin.__new__(CLILoopsMixin)
    host._cmd_plugins("/plugins")

    out = capsys.readouterr().out
    assert "✓" in out
    assert "[not enabled]" not in out
