import asyncio

async def main():
    from src.clients.mcp_client import main as client

    await client()


if __name__ == "__main__":
    asyncio.run(main())
