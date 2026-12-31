import os
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_tavily import TavilySearch
from langchain.agents.middleware import wrap_tool_call

env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

GROQ = os.getenv("GROQ")
TAVILY = os.getenv("TAVILY")

if not GROQ:
    raise ValueError("GROQ API key not found in .env")

if not TAVILY:
    raise ValueError("TAVILY API key not found in .env")


# Middleware: Log tool usage
@wrap_tool_call
def log_tool_usage(req, handler):
    tool_name = req.tool_call["name"]
    tool_args = req.tool_call["args"]
    print(f"\n--- Calling tool: {tool_name}")
    print(f"--- Arguments: {tool_args}")
    res = handler(req)
    print(f"--- Tool '{tool_name}' executed successfully")
    return res

@tool
def current_date_time() -> str:
    """
    Returns the current date and time in dd-MM-yyyy hh:mm:ss format.
    """
    return datetime.now().strftime("%d-%m-%Y %H:%M:%S")

web_search = TavilySearch(
    max_results=5,
    topic="general",
    tavily_api_key=TAVILY
)

llm = init_chat_model(
    "groq:qwen/qwen3.8-27b",
    api_key=GROQ,
    temperature=0.0
)

agent = create_agent(
    llm,
    tools=[current_date_time, web_search],
    middleware=[log_tool_usage],
    system_prompt="""
    You are an intelligent web search assistant.
    Follow these instructions:
    1. Use current_date_time to find the current date and time when required.
    2. Use web_search to search the internet for factual and current information.
    3. Summarize the retrieved information clearly.
    4. Include source URLs in your answer, if available.
    5. Do not use your internal knowledge to answer factual questions.
    6. If you cannot find the answer, say "I don't know".
    """
)

while True:

    question = input("\nAsk Anything (type exit to quit): ").strip()
    if question.lower() == "exit":
        print("Agent stopped.")
        break
    if not question:
        continue
    try:
        result = agent.invoke({
            "messages": [
                {
                    "role": "user",
                    "content": question
                }
            ]
        })

        answer = result["messages"][-1].content

        print("\nAnswer:", answer)
    except Exception as e:
        print("\nError:", e)