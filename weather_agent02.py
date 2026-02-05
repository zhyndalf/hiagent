from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
import os

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "20"))

model = ChatOpenAI(
    openai_api_key=os.environ.get("DEEPSEEK_API_KEY"),
    openai_api_base=os.environ.get("DEEPSEEK_BASE_URL"),
    model="deepseek-chat",
    timeout=TIMEOUT_S,
    max_retries=0,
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
    final_message = result['messages'][-1].content
    print(f"Agent response: {final_message}")
except Exception as exc:
    print(f"agent_error {type(exc).__name__}: {exc}")
