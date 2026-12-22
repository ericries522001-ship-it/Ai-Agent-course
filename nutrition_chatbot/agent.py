"""Nutrition agent: calorie RAG + nutrition Q&A RAG + optional web search + topic guardrail.

Reuses the data and Chroma DB already in this repo (../chroma, ../data).
Uses Gemini (OpenAI-compatible endpoint) when GEMINI_API_KEY is set, otherwise OpenAI.
"""
import csv
import logging
import os
import re
from pathlib import Path

from agents import (
    Agent,
    GuardrailFunctionOutput,
    OpenAIChatCompletionsModel,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    function_tool,
    input_guardrail,
    set_tracing_disabled,
)
from agents.mcp import MCPServerStreamableHttp
from openai import AsyncOpenAI

# Keep API keys out of the logs (Exa's key is part of its request URL).
for _name in ("httpx", "httpcore", "mcp"):
    logging.getLogger(_name).setLevel(logging.WARNING)

# Tracing uploads to OpenAI and needs an OpenAI key, so always turn it off.
set_tracing_disabled(True)

ROOT = Path(__file__).parent.parent

# ---------- LLM provider: Gemini first, OpenAI as fallback ----------
if os.getenv("GEMINI_API_KEY"):
    LLM = OpenAIChatCompletionsModel(
        model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        openai_client=AsyncOpenAI(
            api_key=os.environ["GEMINI_API_KEY"],
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
    )
    print("LLM provider: Gemini", flush=True)
elif os.getenv("OPENAI_API_KEY"):
    LLM = os.getenv("OPENAI_DEFAULT_MODEL", "gpt-4o-mini")
    print(f"LLM provider: OpenAI ({LLM})", flush=True)
else:
    raise RuntimeError(
        "No API key found. Set GEMINI_API_KEY (recommended) or OPENAI_API_KEY "
        "in your .env file or in Render's Environment tab."
    )

# ---------- Data access (Chroma first, CSV keyword fallback) ----------
_calorie_col = _qna_col = None
try:
    import chromadb

    _client = chromadb.PersistentClient(path=str(ROOT / "chroma"))
    _calorie_col = _client.get_collection("nutrition_db")
    _qna_col = _client.get_collection("nutrition_qna")
except Exception as e:  # pragma: no cover
    print(f"[warn] Chroma unavailable ({e}); using CSV fallback for calories.")

_CSV_ROWS: list[dict] = []
with open(ROOT / "data" / "calories.csv", encoding="utf-8") as f:
    _CSV_ROWS = list(csv.DictReader(f))


def _csv_lookup(query: str, n: int) -> list[str]:
    words = set(re.findall(r"[a-z]+", query.lower()))
    scored = []
    for r in _CSV_ROWS:
        name = r["FoodItem"].lower()
        score = sum(1 for w in words if w in name)
        if score:
            scored.append((score, -len(name), r))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [
        f"{r['FoodItem']} ({r['FoodCategory']}): "
        f"{r['Cals_per100grams'].replace(' cal', '')} calories per 100g"
        for _, _, r in scored[:n]
    ]


@function_tool
def calorie_lookup_tool(query: str, max_results: int = 3) -> str:
    """Look up calories per 100g for a single food item (not full meals).

    Args:
        query: The food item, e.g. "banana" or "cheddar cheese".
        max_results: Maximum number of matches to return.
    """
    lines: list[str] = []
    if _calorie_col is not None:
        try:
            res = _calorie_col.query(query_texts=[query], n_results=max_results)
            for m in res["metadatas"][0]:
                lines.append(
                    f"{m['food_item'].title()} ({m['food_category'].title()}): "
                    f"{m['calories_per_100g']} calories per 100g"
                )
        except Exception as e:
            print(f"[warn] Chroma query failed: {e}")
    if not lines:
        lines = _csv_lookup(query, max_results)
    if not lines:
        return f"No nutrition information found for: {query}"
    return "Nutrition Information:\n" + "\n".join(lines)


@function_tool
def nutrition_qa_tool(question: str, max_results: int = 3) -> str:
    """Search the nutritionist Q&A knowledge base for general nutrition/diet questions.

    Args:
        question: The nutrition question in natural language.
        max_results: Maximum number of passages to return.
    """
    if _qna_col is None:
        return "The nutrition Q&A knowledge base is not available."
    try:
        res = _qna_col.query(query_texts=[question], n_results=max_results)
    except Exception as e:
        print(f"[warn] Q&A query failed: {e}")
        return "The nutrition Q&A knowledge base is not available right now."
    docs = res["documents"][0]
    return "\n\n---\n\n".join(docs) if docs else "No relevant Q&A found."


# ---------- Optional web search via Exa MCP ----------
exa_key = os.getenv("EXA_API_KEY")
exa_mcp = (
    MCPServerStreamableHttp(
        name="Exa Search MCP",
        params={"url": f"https://mcp.exa.ai/mcp?exaApiKey={exa_key}", "timeout": 90},
        client_session_timeout_seconds=90,
        cache_tools_list=True,
        max_retry_attempts=1,
    )
    if exa_key
    else None
)

# ---------- Guardrail: stay on food/nutrition ----------
# Plain-text YES/NO answer (no structured output), which works on every provider.
_guard_agent = Agent(
    name="Topic guardrail",
    model=LLM,
    instructions=(
        "Decide whether the user's message is about food, cooking, calories, diet, "
        "or nutrition. Greetings, thanks and follow-up questions in a food/nutrition "
        "conversation count as YES. Reply with exactly one word: YES or NO."
    ),
)


@input_guardrail
async def nutrition_topic_guardrail(
    ctx: RunContextWrapper[None], agent: Agent, input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    try:
        result = await Runner.run(_guard_agent, input, context=ctx.context)
        answer = str(result.final_output).strip().upper()
        off_topic = answer.startswith("NO")
    except Exception as e:  # if the check itself fails, let the main agent answer
        print(f"[warn] Guardrail check failed: {type(e).__name__}: {e}", flush=True)
        off_topic = False
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=off_topic)


# ---------- Main agent ----------
INSTRUCTIONS = """
You are a friendly, concise nutrition assistant.

Tools:
- calorie_lookup_tool: calories per 100g for single foods. ALWAYS use it for calorie
  numbers, even if you remember them; only use a result that matches the requested food.
- nutrition_qa_tool: general nutrition/diet questions (symptoms, vitamins, healthy eating).
{web_line}

For a meal: list ingredients with approximate quantities for ONE serving, calories for
each (from the tool, scaled from per-100g), and the total. Use markdown. Don't call
calorie_lookup_tool more than 10 times per answer. State assumptions briefly.
You only discuss food and nutrition. You are not a doctor; for medical issues suggest
seeing a professional.
"""

nutrition_agent = Agent(
    name="Nutrition Assistant",
    model=LLM,
    instructions=INSTRUCTIONS.format(
        web_line=(
            "- Exa web search: use it to find a meal's typical ingredients when unsure."
            if exa_mcp
            else "- (No web search configured; rely on your knowledge for typical recipes.)"
        )
    ),
    tools=[calorie_lookup_tool, nutrition_qa_tool],
    mcp_servers=[exa_mcp] if exa_mcp else [],
    input_guardrails=[nutrition_topic_guardrail],
)