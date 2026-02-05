from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_openai import ChatOpenAI
import os

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "20"))
# model = init_chat_model(
#     model="claude-sonnet-4-5-20250929",
#     model_provider="anthropic",
#     base_url=os.getenv("TRANSIT_API_BASE_URL"),
#     api_key=os.getenv("TRANSIT_API_KEY"),
#     timeout=TIMEOUT_S,
#     max_retries=0,
# )
model = ChatOpenAI(
    # Replace with your API Key     
    openai_api_key=os.environ.get("TRANSIT_API_KEY"), 
    # The base URL for model invocation
    openai_api_base=os.environ.get("TRANSIT_API_BASE_URL"),   
    # Replace with Model ID
    model="claude-sonnet-4-5-20250929", 
)
agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)
try:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "what is the weather in sf"}]}
    )
    print(result)
except Exception as exc:
    # Surface the failure quickly instead of hanging.
    print(f"agent_error {type(exc).__name__}: {exc}")
