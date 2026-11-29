"""The ``p2predict`` entry point: ``p2predict mcp`` starts the MCP server,
everything else is the prediction CLI.

MCP registries launch PyPI servers as ``uvx <package> <args>``, so
``p2predict mcp`` is the command they run. These tests pin the dispatch, the
help text it shows, and that ``~`` in ``--models-dir`` is expanded (clients
start the server without a shell).
"""

import json
import subprocess
import sys

import pytest

from p2predict.cli import entry


def test_mcp_subcommand_reaches_the_server_with_its_own_help(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["p2predict", "mcp", "--help"])
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith("usage: p2predict mcp")
    assert "--models-dir" in out


def test_other_arguments_still_reach_the_prediction_cli(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["p2predict", "--help"])
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 0
    out = " ".join(capsys.readouterr().out.split())  # Click wraps the epilog
    assert "--predict_using" in out
    assert "p2predict mcp --models-dir DIR" in out


def test_models_dir_tilde_is_expanded(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows expanduser
    monkeypatch.setattr(
        sys, "argv", ["p2predict", "mcp", "--models-dir", "~/P2Predict/models", "--print-config"]
    )
    entry.main()
    out = capsys.readouterr().out
    blob = json.loads(out[out.index("{"): out.rindex("}") + 1])
    args = blob["mcpServers"]["p2predict"]["args"]
    models_dir = args[args.index("--models-dir") + 1]
    assert "~" not in models_dir
    assert models_dir.startswith(str(tmp_path.resolve()))


def test_dispatch_imports_only_the_side_it_runs():
    """Starting the server must not load the interactive CLI, and the CLI must
    not load the MCP SDK. Checked in a fresh interpreter so other tests'
    imports don't hide a regression."""
    code = (
        "import sys\n"
        "sys.argv = ['p2predict', 'mcp', '--version']\n"
        "from p2predict.cli import entry\n"
        "try:\n"
        "    entry.main()\n"
        "except SystemExit:\n"
        "    pass\n"
        "print('questionary' in sys.modules, 'p2predict.cli.predict' in sys.modules)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip().splitlines()[-1] == "False False"
