"""Entry point for the ``p2predict`` command.

``p2predict mcp [...]`` starts the MCP server, the interface agents use.
Anything else is the existing prediction CLI, unchanged.

The dispatch happens before either side is imported, so starting the server
never loads the interactive CLI stack and running the CLI never loads the
MCP SDK. ``p2predict mcp`` is also how MCP registries launch the server: they
run ``uvx p2predict mcp ...``, so the package name has to be a command that
can start it.
"""

import sys


def main() -> None:
    argv = sys.argv[1:]
    if argv[:1] == ["mcp"]:
        from p2predict.mcp.server import main as mcp_main

        mcp_main(argv[1:], prog="p2predict mcp")
        return

    from p2predict.cli.predict import main as predict_main

    predict_main()
