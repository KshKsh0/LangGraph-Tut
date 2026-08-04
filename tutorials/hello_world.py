from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langgraph.graph import MessagesState , StateGraph , START , END
from langgraph.checkpoint.memory import InMemorySaver

import uuid

llm= model = ChatOllama(
    model="llama3.1:8b",
    temperature=0,
)

def prompt_llm(state:MessagesState):
    response = llm.invoke(state['messages'])
    return {'messages': [response]}

graph_builder = StateGraph(MessagesState)
graph_builder.add_node(prompt_llm )
graph_builder.add_edge(START , 'prompt_llm')
graph_builder.add_edge('prompt_llm',END)

checkpointer = InMemorySaver()
graph = graph_builder.compile(checkpointer=checkpointer)

config = {'configurable':{'thread_id': uuid.uuid4()}}
while True:
    user_message = input('enter message:')
    print(graph.invoke({'messages' : [{'role':'user' , 'content':user_message}]} , config= config))