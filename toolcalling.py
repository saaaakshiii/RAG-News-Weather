# tool binding and tool calling

from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from rich import print
from langchain_core.messages import HumanMessage
# Doc string tells the LLM about the use case of the tool
# 1. Creating the tool

@tool
def get_text_length(text: str)->int:
    """Returns the number of character in a given text"""
    return len(text)

tools ={
    "get_text_length" : get_text_length
}

llm =ChatMistralAI(model = "mistral-small-2506")

# 2. Tool binding
llm_with_tool = llm.bind_tools([get_text_length])

result = llm_with_tool.invoke("Returns the number of character in a given text : 'hello how are you' ")

# 3. execute the tool
# if result.tool_calls:
#     tool_call = result.tool_calls[0]

#     # 4. Send back to LLM
#     tool_name = tool_call["name"]
#     tool_args = tool_call["args"]

#     tool_result = get_text_length.invoke(tool_args)

#     final_response = llm.invoke(f"The length of text is {tool_result}")

#     print(final_response.content)

# print(result.tool_calls[0])

# print(get_text_length.invoke({'name': 'get_text_length', 'args': {'text': 'hello how are you'}, 'id': 'wQ4lFMbV0', 'type': 'tool_call'}))

messages = []
prompt = input("You: ")
query = HumanMessage(prompt)
messages.append(query)

result = llm_with_tool.invoke(messages)
messages.append(result)

# Executing the tool
if result.tool_calls:
    tool_name=result.tool_calls[0]["name"]
    tool_message = tools[tool_name].invoke(result.tool_calls[0])
    messages.append(tool_message)

result = llm_with_tool.invoke(messages)
print(result.content)