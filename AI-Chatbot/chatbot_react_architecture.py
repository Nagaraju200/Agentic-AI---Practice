import os
from typing import Annotated

# TypedDict is basically to tell that at runtime we want whatever information to be stored as a Dict
from typing_extensions import TypedDict
from langchain_core.tools import Tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv 
from langchain_groq import ChatGroq
from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition
from IPython.display import Image,display

from langgraph.types import Command,interrupt

load_dotenv()

user_query  =input("Hi! Please type in your query to ask the chatbot.")

#ID to identify the conversation
config = {"configurable": {"thread_id": "1"}}

checkpoint = MemorySaver()

class State(TypedDict):
    messages:Annotated[list,add_messages]

llm = ChatGroq(model = "llama-3.3-70b-versatile")

search_tool = TavilySearch(max_results = 2)

# Custom function to add to the LLM
def addition(a:int,b:int)->int :
    """
    Multiply two integers a and b

    Input:
    a --> First input integer variable
    b --> Second input integer variable

    Output:
    Return an integer which is product of a and b
    """
    return a+b

@tool
def human_assistance(query:str)-> str:
    """Request assistance from a human when asked by the user or when deemed neccessary"""
    human_response = interrupt({"query":query})
    return human_response["data"]

#Binding tools defined to LLM for it to call when required
tools = [search_tool,addition,human_assistance]
llm_with_tool = llm.bind_tools(tools)

def chatbot_with_tool(state:State):
    return {"messages":[llm_with_tool.invoke(state["messages"])]}

#Defining Stategraph 
tool_graph =  StateGraph(State)

tool_graph.add_node("chatbot_with_tool",chatbot_with_tool)
tool_graph.add_node("tools",ToolNode(tools))

## Adding edges
tool_graph.add_edge(START,"chatbot_with_tool")
tool_graph.add_conditional_edges(
    "chatbot_with_tool"
    # If the latest message from assistant is a tool call -> tools_condition routes to tools node.
    # if the latest message from assistant is not a tool call -> tools_condition routes to END node.
    ,tools_condition)

#Below condition makes it ReAct architecture, making sure that all of the users questions are answered before
#ending the session
tool_graph.add_edge("tools","chatbot_with_tool")

graph = tool_graph.compile(checkpointer=checkpoint)

#Graph of Chatbot Decision Making
print("Graph of Chatbot Decision Making Process")
display(Image(graph.get_graph().draw_mermaid_png()))

response = graph.invoke({"messages": user_query})

for m in response['messages']:
    m.pretty_print()