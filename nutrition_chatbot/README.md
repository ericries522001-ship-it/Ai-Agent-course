# Nutrition Chatbot (built from the AI Agents course repo)

Combines the course pieces into one app: calorie RAG (Chroma `nutrition_db`), nutritionist
Q&A RAG (`nutrition_qna`), optional Exa web search (MCP), a food-only guardrail,
conversation memory, streaming UI with tool steps, and optional login.

## Run
```bash
pip install -r ../requirements.txt     # from repo root
cp ../.env.template ../.env            # add OPENAI_API_KEY (EXA_API_KEY optional)
cd nutrition_chatbot
chainlit run app.py --port 10000       # web UI  ->  http://localhost:10000
python cli.py                          # or terminal chat
```
Login is enabled only if `CHAINLIT_USERNAME`, `CHAINLIT_PASSWORD` and `CHAINLIT_AUTH_SECRET`
(`chainlit create-secret`) are set in `.env`.
