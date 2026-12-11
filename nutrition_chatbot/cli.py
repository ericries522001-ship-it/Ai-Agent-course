"""Terminal version:  python cli.py"""
import asyncio

import dotenv

dotenv.load_dotenv()
from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession  # noqa: E402

from agent import exa_mcp, nutrition_agent  # noqa: E402


async def main():
    session = SQLiteSession("cli")
    if exa_mcp:
        await exa_mcp.connect()
    print("🥗 Nutrition chatbot (type 'quit' to exit)")
    while (q := input("\nYou: ").strip()).lower() not in {"quit", "exit"}:
        try:
            r = await Runner.run(nutrition_agent, q, session=session)
            print(f"\nBot: {r.final_output}")
        except InputGuardrailTripwireTriggered:
            print("\nBot: I can only help with food and nutrition.")
    if exa_mcp:
        await exa_mcp.cleanup()


asyncio.run(main())
