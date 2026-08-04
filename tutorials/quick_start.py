import uuid
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore

from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode

from helpers.CodingFunctions import (
    list_files,
    read_file,
    write_file,
    replace_in_file,
    run_python_tests,
)

from prompts import CODING_SYSTEM_PROMPT


# =========================================================
# Knowledge base
# =========================================================

KNOWLEDGE = [
    (
        "Ahmad Al-Hmouz is currently improving his coding and "
        "AI engineering skills while searching for a job."
    ),
    (
        "NeuralNine is a YouTube channel focused on programming, "
        "AI, and software engineering tutorials."
    ),
    (
        "LangGraph is a library for building stateful, "
        "multi-agent applications on top of LangChain."
    ),
    (
        "A StateGraph in LangGraph defines nodes and edges "
        "that operate on a shared typed state."
    ),
    (
        "Checkpointers like InMemorySaver let LangGraph persist "
        "conversation state across invocations using a thread_id."
    ),
    (
        "RAG combines a retriever over a knowledge base with an "
        "LLM to ground answers in source documents."
    ),
]


# =========================================================
# Embeddings and vector store
# =========================================================

embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest",
)

vector_store = InMemoryVectorStore(embeddings)

vector_store.add_documents(
    [
        Document(page_content=text)
        for text in KNOWLEDGE
    ]
)


# =========================================================
# Coding tools
# =========================================================

CODE_TOOLS = [
    list_files,
    read_file,
    write_file,
    replace_in_file,
    run_python_tests,
]


# =========================================================
# Models
# =========================================================

# Used for classification, chat, and RAG.
base_llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0,
)

# Used only by the coding agent.
code_llm = base_llm.bind_tools(CODE_TOOLS)


# =========================================================
# State and structured output
# =========================================================

class IntentClassifier(BaseModel):
    message_intent: Literal[
        "chat",
        "knowledge",
        "code",
    ] = Field(
        ...,
        description=(
            "Classify whether the user wants casual conversation, "
            "knowledge retrieval, or coding assistance."
        ),
    )


class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_intent: Literal[
        "chat",
        "knowledge",
        "code",
    ] | None


classifier_llm = base_llm.with_structured_output(
    IntentClassifier
)


# =========================================================
# Classifier
# =========================================================

def classify_intent(state: State):
    latest_message = state["messages"][-1].content

    result = classifier_llm.invoke(
        [
            {
                "role": "system",
                "content": """
Classify the user's latest message into exactly one category:

- chat: greetings, casual conversation, or social messages
- knowledge: questions that should be answered from the knowledge base
- code: requests to inspect, create, explain, debug, test, or modify code
""",
            },
            {
                "role": "user",
                "content": latest_message,
            },
        ]
    )

    print(f"[ROUTE] {result.message_intent}")

    return {
        "message_intent": result.message_intent,
    }


# =========================================================
# Chat agent
# =========================================================

def prompt_llm_chat(state: State):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a friendly and talkative chatbot."
            ),
        },
        *state["messages"],
    ]

    response = base_llm.invoke(messages)

    return {
        "messages": [response],
    }


# =========================================================
# RAG agent
# =========================================================

def prompt_llm_rag(state: State):
    query = state["messages"][-1].content

    results = vector_store.similarity_search_with_relevance_scores(
        query,
        k=3,
    )

    print("\n[RETRIEVED DOCUMENTS]")

    for document, score in results:
        print(
            f"{score:.3f} | {document.page_content}"
        )

    context = "\n".join(
        f"- {document.page_content}"
        for document, _ in results
    )

    response = base_llm.invoke(
        [
            {
                "role": "system",
                "content": f"""
You are a RAG assistant.

Answer using only the supplied context.
If the context does not contain the answer, say:
"I don't know based on the available knowledge."

Context:
{context}
""",
            },
            {
                "role": "user",
                "content": query,
            },
        ]
    )

    return {
        "messages": [response],
    }


# =========================================================
# Coding agent
# =========================================================

def prompt_llm_code(state: State):
    messages = [
        SystemMessage(
            content=CODING_SYSTEM_PROMPT
        ),
        *state["messages"],
    ]

    response = code_llm.invoke(messages)

    print(
        "[CODE AGENT TOOL CALLS]",
        response.tool_calls,
    )

    return {
        "messages": [response],
    }


# =========================================================
# Coding-agent routing
# =========================================================

def route_after_coding_agent(state: State) -> str:
    last_message = state["messages"][-1]

    if (
        isinstance(last_message, AIMessage)
        and last_message.tool_calls
    ):
        return "use_tools"

    return "finished"


# ToolNode actually executes the requested tools.
coding_tool_node = ToolNode(CODE_TOOLS)


# =========================================================
# Build graph
# =========================================================

graph_builder = StateGraph(State)

graph_builder.add_node(
    "classifier",
    classify_intent,
)

graph_builder.add_node(
    "chat_agent",
    prompt_llm_chat,
)

graph_builder.add_node(
    "rag_agent",
    prompt_llm_rag,
)

graph_builder.add_node(
    "coding_agent",
    prompt_llm_code,
)

graph_builder.add_node(
    "coding_tools",
    coding_tool_node,
)


# Start by classifying the request.
graph_builder.add_edge(
    START,
    "classifier",
)


# Route to the correct agent.
graph_builder.add_conditional_edges(
    "classifier",
    lambda state: state["message_intent"],
    {
        "chat": "chat_agent",
        "knowledge": "rag_agent",
        "code": "coding_agent",
    },
)


# Normal agents finish after responding.
graph_builder.add_edge(
    "chat_agent",
    END,
)

graph_builder.add_edge(
    "rag_agent",
    END,
)


# Coding agent either requests tools or finishes.
graph_builder.add_conditional_edges(
    "coding_agent",
    route_after_coding_agent,
    {
        "use_tools": "coding_tools",
        "finished": END,
    },
)


# After tools execute, return their output to the coding model.
graph_builder.add_edge(
    "coding_tools",
    "coding_agent",
)


# =========================================================
# Compile
# =========================================================

checkpointer = InMemorySaver()

graph = graph_builder.compile(
    checkpointer=checkpointer,
)

config = {
    "configurable": {
        "thread_id": str(uuid.uuid4()),
    },
    "recursion_limit": 20,
}


# =========================================================
# CLI loop
# =========================================================

while True:
    user_message = input("\nEnter message: ").strip()

    if user_message.lower() in {
        "exit",
        "quit",
    }:
        break

    if not user_message:
        continue

    try:
        result = graph.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": user_message,
                    }
                ]
            },
            config=config,
        )

        final_message = result["messages"][-1]

        print("\nAssistant:")
        print(final_message.content)

    except Exception as error:
        print(
            f"\nThe graph failed: "
            f"{type(error).__name__}: {error}"
        )