from dotenv import load_dotenv
load_dotenv()

import os
import requests

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
from rich import print


# Weather Tool
@tool
def get_weather(city: str) -> str:
    """Get current weather of a city"""

    API_KEY = os.getenv("OPENWEATHER_API_KEY")

    url = f"http://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={API_KEY}&units=metric"

    response = requests.get(url)
    data = response.json()

    if str(data.get("cod")) != "200":
        return f"Error: {data.get('message', 'Could not fetch weather')}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]

    return f"Weather in {city}: {desc}, {temp}°C"


# Tavily Tool
tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

@tool
def get_news(city: str) -> str:
    """Get latest news about a city"""
    
    response = tavily_client.search(
        query=f"latest news in {city}",
        search_depth="basic",
        max_results=3
    )
    
    results = response.get("results", [])
    
    if not results:
        return f"No news found for {city}"
    
    news_list = []
    
    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")
        
        news_list.append(
            f"- {title}\n  🔗 {url}\n  📝 {snippet[:100]}..."
        )
    
    return f"Latest news in {city}:\n\n" + "\n\n".join(news_list)


# LLM
llm = ChatMistralAI(model="mistral-small-2506")

# Tool dictionary
tools = {
    "get_weather": get_weather,
    "get_news": get_news
}

# Bind tools
llm_with_tool = llm.bind_tools(
    [get_weather, get_news]
)

# Conversation memory
messages = []

print("City intelligence system")
print("Type exit to quit")


while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    messages.append(
        HumanMessage(content=user_input)
    )

    while True:

        result = llm_with_tool.invoke(messages)

        messages.append(result)

        # TOOL CALL
        if result.tool_calls:

            for tool_call in result.tool_calls:

                tool_name = tool_call["name"]

                confirm = input(
                    f"Agent wants to call {tool_name}. Approve? (y/n): "
                )

                if confirm.lower() != "y":
                    print("Tool call denied")
                    continue

                # Correct dictionary usage
                tool_result = tools[tool_name].invoke(
                    tool_call["args"]
                )

                messages.append(
                    ToolMessage(
                        content=tool_result,
                        tool_call_id=tool_call["id"]
                    )
                )

            continue

        # NORMAL RESPONSE
        else:
            print("\nAssistant:", result.content)
            break