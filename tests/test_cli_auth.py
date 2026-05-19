from typer.testing import CliRunner

from cli import main as cli_main


def test_root_command_still_runs_analysis_by_default(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli_main,
        "run_analysis",
        lambda checkpoint=False: calls.append({"checkpoint": checkpoint}),
    )

    result = CliRunner().invoke(cli_main.app, [])

    assert result.exit_code == 0
    assert calls == [{"checkpoint": False}]


def test_auth_help_lists_openai_codex_login():
    result = CliRunner().invoke(cli_main.app, ["auth", "--help"])

    assert result.exit_code == 0
    assert "openai-codex-login" in result.output
