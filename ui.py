from dotenv import load_dotenv
load_dotenv()

import os
import requests
import streamlit as st

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from langchain.agents import create_agent
from tavily import TavilyClient


# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="City Intelligence Agent",
    page_icon="🌍",
    layout="centered"
)

st.title("🌍 City Intelligence Agent")
st.markdown("Get weather updates and latest city news using AI.")


# -----------------------------
# WEATHER TOOL
# -----------------------------
@tool
def get_weather(city: str) -> str:
    """Get current weather of a city"""

    API_KEY = os.getenv("OPENWEATHER_API_KEY")

    url = (
        f"http://api.openweathermap.org/data/2.5/weather"
        f"?q={city},IN&appid={API_KEY}&units=metric"
    )

    response = requests.get(url)
    data = response.json()

    if str(data.get("cod")) != "200":
        return f"❌ Error: {data.get('message', 'Could not fetch weather')}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]

    return f"🌤 Weather in {city}: {desc}, {temp}°C"


# -----------------------------
# TAVILY TOOL
# -----------------------------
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
        return f"❌ No news found for {city}"

    news_list = []

    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")

        news_list.append(
            f"""
### 📰 {title}

🔗 {url}

📝 {snippet[:150]}...
"""
        )

    return "\n".join(news_list)


# -----------------------------
# LLM
# -----------------------------
llm = ChatMistralAI(
    model="mistral-small-2506"
)


# -----------------------------
# AGENT
# -----------------------------
agent = create_agent(
    llm,
    tools=[get_weather, get_news],
    system_prompt="You are a helpful city assistant."
)


# -----------------------------
# CHAT HISTORY
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# -----------------------------
# USER INPUT
# -----------------------------
user_input = st.chat_input("Ask about weather or city news...")

if user_input:

    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    # Show user message
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            result = agent.invoke({
                "messages": [
                    {
                        "role": "user",
                        "content": user_input
                    }
                ]
            })

            bot_response = result["messages"][-1].content

            st.markdown(bot_response)

    # Store assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": bot_response
    })