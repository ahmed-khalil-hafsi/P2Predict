"""Call P2Predict's MCP tools the way an AI agent does.

This case study drives P2Predict through its MCP server (stdio), not the
Python API, so every number in the README is what an agent connected to
``p2predict mcp`` would get back. ``call(models_dir, [(tool, args), ...])``
starts the server once, runs the calls in order and returns their parsed JSON.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
DATA_DIR = HERE / "data"


async def _run(models_dir: Path, calls: list[tuple[str, dict]]) -> list[dict]:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "p2predict.mcp", "--models-dir", str(models_dir)],
    )
    out = []
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            for tool, args in calls:
                result = await session.call_tool(tool, args)
                text = result.content[0].text
                try:
                    out.append(json.loads(text))
                except json.JSONDecodeError:
                    raise RuntimeError(f"{tool} failed: {text}") from None
    return out


def call(calls: list[tuple[str, dict]], models_dir: Path = MODELS_DIR) -> list[dict]:
    models_dir.mkdir(parents=True, exist_ok=True)
    return asyncio.run(_run(models_dir, calls))


def latest_model_id(models_dir: Path = MODELS_DIR) -> str:
    models = sorted(models_dir.glob("*_price_per_hour_*.model"), key=lambda p: p.stat().st_mtime)
    if not models:
        raise SystemExit(f"No model in {models_dir}. Run train.py first.")
    return models[-1].stem
