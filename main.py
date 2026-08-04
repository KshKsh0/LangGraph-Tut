import uuid
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore

from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode

from helpers.CodingFuncitons import (
    list_files,
    read_file,
    write_file,
    replace_in_file,
    run_python_tests,
)

from prompts import CODING_SYSTEM_PROMPT


# =========================================================
# Local knowledge base
# =========================================================

KNOWLEDGE = [
    (
        "Ahmad Al-Hmouz is learning software development and "
        "building AI projects while searching for a job."
    ),
    (
        "NeuralNine is a YouTube channel focused on programming, "
        "AI, and software engineering tutorials."
    ),
    (
        "LangGraph is a library for building stateful and "
        "multi-agent applications on top of LangChain."
    ),
    (
        "A StateGraph in LangGraph defines nodes and edges that "
        "operate on shared typed state."
    ),
    (
        "Checkpointers such as InMemorySaver let LangGraph persist "
        "conversation state across invocations using a thread ID."
    ),
    (
        "RAG, or Retrieval-Augmented Generation, combines a retriever "
        "over a knowledge base with an LLM to ground answers in "
        "retrieved documents."
    ),
]


# =========================================================
# Embedding model and vector store
# =========================================================

embedding_model = OllamaEmbeddings(
    model="nomic-embed-text:latest",
)

vector_store = InMemoryVectorStore(
    embedding=embedding_model,
)

documents = [
    Document(page_content=text)
    for text in KNOWLEDGE
]

vector_store.add_documents(documents)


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
# Language models
# =========================================================

base_llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0,
)

# Only the coding agent receives coding tools.
code_llm = base_llm.bind_tools(CODE_TOOLS)


# =========================================================
# Intent classifier
# =========================================================

class IntentClassifier(BaseModel):
    message_intent: Literal[
        "chat",
        "knowledge",
        "code",
    ] = Field(
        ...,
        description=(
            "Classify the user's request. "
            "Use 'chat' for casual conversation or general questions. "
            "Use 'knowledge' for questions about the local knowledge base. "
            "Use 'code' when the user wants to inspect, modify, create, "
            "debug, or test project files."
        ),
    )


structured_llm = base_llm.with_structured_output(
    IntentClassifier
)


# =========================================================
# Graph state
# =========================================================

class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_intent: str | None


# =========================================================
# Classifier node
# =========================================================

def classify_intent(state: State):
    """
    Classify the user's latest message into:
    chat, knowledge, or code.
    """

    latest_message = state["messages"][-1].content

    result = structured_llm.invoke(
        [
            {
                "role": "system",
                "content": (
                    "Classify the user's request into exactly one category:\n\n"
                    "chat: Casual conversation or a general question that "
                    "does not require project files.\n\n"
                    "knowledge: A question that should be answered using "
                    "the local knowledge base.\n\n"
                    "code: A request to read, create, modify, debug, inspect, "
                    "or test code and project files."
                ),
            },
            {
                "role": "user",
                "content": latest_message,
            },
        ]
    )

    print(
        "[CLASSIFIED INTENT]",
        result.message_intent,
    )

    return {
        "message_intent": result.message_intent
    }


# =========================================================
# Chat-agent node
# =========================================================

def prompt_llm_chat(state: State):
    """Handle normal conversation."""

    messages = [
        {
            "role": "system",
            "content": (
                "You are a friendly chatbot. "
                "Answer clearly and naturally."
            ),
        },
        *state["messages"],
    ]

    response = base_llm.invoke(messages)

    return {
        "messages": [response]
    }


# =========================================================
# RAG-agent node
# =========================================================

def prompt_llm_rag(state: State):
    """Retrieve relevant documents and answer from them."""

    query = state["messages"][-1].content

    documents = vector_store.similarity_search(
        query=query,
        k=3,
    )

    context = "\n".join(
        f"- {document.page_content}"
        for document in documents
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a retrieval-based assistant.\n"
                "Answer the question using only the supplied context.\n"
                "Do not use outside knowledge.\n"
                "If the context does not clearly contain the answer, say:\n"
                "\"I don't know based on my knowledge base.\"\n\n"
                f"Context:\n{context}"
            ),
        },
        *state["messages"],
    ]

    response = base_llm.invoke(messages)

    return {
        "messages": [response]
    }


# =========================================================
# Coding-agent node
# =========================================================

def prompt_llm_code(state: State):
    """
    Let the coding model inspect the conversation and either:
    1. Request a coding tool.
    2. Return a final answer.
    """

    messages = [
        SystemMessage(
            content=CODING_SYSTEM_PROMPT
        ),
        *state["messages"],
    ]

    response = code_llm.invoke(messages)

    if response.tool_calls:
        print(
            "[CODE AGENT TOOL CALLS]",
            response.tool_calls,
        )

    return {
        "messages": [response]
    }


# =========================================================
# Routing functions
# =========================================================

def route_by_intent(
    state: State,
) -> Literal[
    "chat_agent",
    "rag_agent",
    "coding_agent",
]:
    """Route the request according to its classified intent."""

    intent = state.get("message_intent")

    routes = {
        "chat": "chat_agent",
        "knowledge": "rag_agent",
        "code": "coding_agent",
    }

    return routes.get(
        intent,
        "chat_agent",
    )


def route_after_code_agent(
    state: State,
) -> Literal[
    "coding_tools",
    "__end__",
]:
    """
    If the coding model requested a tool, go to coding_tools.

    If it returned a normal answer, finish the graph.
    """

    last_message = state["messages"][-1]

    tool_calls = getattr(
        last_message,
        "tool_calls",
        None,
    )

    if tool_calls:
        return "coding_tools"

    return END


# =========================================================
# Build graph
# =========================================================

graph_builder = StateGraph(State)


# Add normal nodes.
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


# ToolNode executes tool calls produced by the coding model.
graph_builder.add_node(
    "coding_tools",
    ToolNode(CODE_TOOLS),
)


# Start every request by classifying it.
graph_builder.add_edge(
    START,
    "classifier",
)


# Route from the classifier to the selected agent.
graph_builder.add_conditional_edges(
    "classifier",
    route_by_intent,
    {
        "chat_agent": "chat_agent",
        "rag_agent": "rag_agent",
        "coding_agent": "coding_agent",
    },
)


# Chat and RAG finish after one response.
graph_builder.add_edge(
    "chat_agent",
    END,
)

graph_builder.add_edge(
    "rag_agent",
    END,
)


# Coding agent either calls a tool or finishes.
graph_builder.add_conditional_edges(
    "coding_agent",
    route_after_code_agent,
    {
        "coding_tools": "coding_tools",
        END: END,
    },
)


# After executing a tool, return the result to the coding agent.
graph_builder.add_edge(
    "coding_tools",
    "coding_agent",
)


# =========================================================
# Compile graph with memory
# =========================================================

checkpointer = InMemorySaver()

graph = graph_builder.compile(
    checkpointer=checkpointer,
)


# Calling uuid.uuid4() creates a real unique identifier.
thread_id = str(uuid.uuid4())

config = {
    "configurable": {
        "thread_id": thread_id
    }
}


# =========================================================
# Terminal chat loop
# =========================================================

def main():
    print("Agent started.")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        try:
            user_message = input(
                "\nEnter message: "
            ).strip()

            if not user_message:
                continue

            if user_message.lower() in {
                "exit",
                "quit",
            }:
                print("Goodbye.")
                break

            result = graph.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": user_message,
                        }
                    ],
                    "message_intent": None,
                },
                config=config,
            )

            final_message = result["messages"][-1]
            final_content = final_message.content

            print("\nAssistant:")

            if isinstance(final_content, str):
                print(final_content)

            elif isinstance(final_content, list):
                # Some chat models return structured content blocks.
                for block in final_content:
                    if isinstance(block, dict):
                        print(
                            block.get(
                                "text",
                                str(block),
                            )
                        )
                    else:
                        print(block)

            else:
                print(str(final_content))

        except KeyboardInterrupt:
            print("\nGoodbye.")
            break

        except Exception as error:
            print(
                "\nApplication error:"
            )
            print(
                f"{type(error).__name__}: {error}"
            )


if __name__ == "__main__":
    main()