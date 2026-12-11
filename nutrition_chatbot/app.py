"""Chainlit UI. Run:  chainlit run app.py --port 10000"""
import os

import chainlit as cl
import dotenv

dotenv.load_dotenv()

from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession  # noqa: E402
from openai.types.responses import ResponseTextDeltaEvent  # noqa: E402

from agent import exa_mcp, nutrition_agent  # noqa: E402


@cl.set_starters
async def starters():
    return [
        cl.Starter(label="Full English breakfast", message="How many calories are in a full English breakfast?"),
        cl.Starter(label="Banana vs apple", message="Compare calories in a banana and an apple."),
        cl.Starter(label="Protein sources", message="What are good vegetarian protein sources?"),
        cl.Starter(label="Malnutrition signs", message="What are the physical signs of malnutrition?"),
    ]


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("agent_session", SQLiteSession(f"chat_{cl.user_session.get('id')}"))
    if exa_mcp:
        await exa_mcp.connect()


@cl.on_chat_end
async def on_chat_end():
    if exa_mcp:
        await exa_mcp.cleanup()


@cl.on_message
async def on_message(message: cl.Message):
    session = cl.user_session.get("agent_session")
    msg = cl.Message(content="")
    try:
        result = Runner.run_streamed(nutrition_agent, message.content, session=session)
        async for event in result.stream_events():
            if event.type == "raw_response_event":
                if isinstance(event.data, ResponseTextDeltaEvent):
                    await msg.stream_token(event.data.delta)
                else:
                    item = getattr(event.data, "item", None)
                    if getattr(item, "type", None) == "function_call" and item.arguments:
                        async with cl.Step(name=item.name, type="tool") as step:
                            step.input = item.arguments
    except InputGuardrailTripwireTriggered:
        msg.content = "🥗 I can only help with food, calories and nutrition. Try asking about a meal or ingredient!"
    await msg.send()


# Optional login: enabled only if both vars are set in .env
if os.getenv("CHAINLIT_USERNAME") and os.getenv("CHAINLIT_PASSWORD"):

    @cl.password_auth_callback
    def auth_callback(username: str, password: str):
        if (username, password) == (os.getenv("CHAINLIT_USERNAME"), os.getenv("CHAINLIT_PASSWORD")):
            return cl.User(identifier=username, metadata={"role": "student"})
        return None
