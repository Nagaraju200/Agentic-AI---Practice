import os
from typing import Annotated

# TypedDict is basically to tell that at runtime we want whatever information to be stored as a Dict
from typing_extensions import TypedDict

from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv 
from langchain_groq import ChatGroq
from langchain.chat_models import init_chat_model

load_dotenv()

user_query  =input("Hi! Please type in your query to ask the chatbot.")

# State is nothing but a schema or information on the inputs that are passed to each node in the graph. Here we are defining the state class, 
#expecting the input to each node to be a dictionary.
class State(TypedDict):
    messages:Annotated[list,add_messages]

llm = ChatGroq(model = "llama-3.3-70b-versatile")

def chatbot(state:State):
    return {"messages":[llm.invoke(state["messages"])]}

graph_builder =  StateGraph(State)
graph_builder.add_node("chatbot_nrt",chatbot)
graph_builder.add_edge(START,"chatbot_nrt")
graph_builder.add_edge("chatbot_nrt",END)

graph = graph_builder.compile()

from IPython.display import Image,display

try:
    display(Image(graph.get_graph().draw_mermaid_png()))
except Exception:
    pass

response = graph.invoke({"messages": user_query})

for m in response['messages']:
    m.pretty_print()

