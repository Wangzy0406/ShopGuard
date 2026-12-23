import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.core.config import settings


@asynccontextmanager
async def open_tools():
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.agents.tools"],
        env={"DSN": settings.dsn},
    )
    async with stdio_client(params) as pipes, ClientSession(*pipes) as tools:
        await tools.initialize()
        yield tools
