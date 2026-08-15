import uuid
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.vectorstores import InMemoryVectorStore

from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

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


# Tools that require human approval before execution.
SENSITIVE_TOOLS = {
    "write_file",
    "replace_in_file",
    "run_python_tests",
}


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
    """
    Handle normal conversation.
    """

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
    """
    Retrieve relevant documents and answer from them.
    """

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

    1. Request one or more coding tools.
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
# Human-in-the-loop node
# =========================================================

def human_review(
    state: State,
) -> Command[
    Literal[
        "coding_tools",
        "coding_agent",
    ]
]:
    """
    Pause execution and ask the human whether sensitive
    coding tool calls should be executed.

    approve:
        Continue to ToolNode.

    reject:
        Add ToolMessages explaining that the calls were rejected
        and return control to the coding agent.
    """

    last_message = state["messages"][-1]

    tool_calls = last_message.tool_calls

    # interrupt() pauses the graph here.
    # When the graph is resumed using Command(resume=...),
    # that resume value becomes the return value of interrupt().
    decision = interrupt(
        {
            "question": (
                "The coding agent wants to execute "
                "one or more sensitive tools."
            ),
            "tool_calls": [
                {
                    "name": tool_call["name"],
                    "args": tool_call["args"],
                }
                for tool_call in tool_calls
            ],
        }
    )

    action = decision.get("action")

    # -----------------------------------------------------
    # APPROVED
    # -----------------------------------------------------

    if action == "approve":

        print(
            "[HUMAN REVIEW] Tool call approved."
        )

        return Command(
            goto="coding_tools"
        )

    # -----------------------------------------------------
    # REJECTED
    # -----------------------------------------------------

    feedback = decision.get(
        "feedback",
        "The user rejected the requested action.",
    )

    print(
        "[HUMAN REVIEW] Tool call rejected."
    )

    # The AIMessage already contains tool calls.
    #
    # Every tool call needs a corresponding ToolMessage
    # before sending the conversation back to the LLM.
    #
    # Instead of executing the tools, we create ToolMessages
    # explaining that the human rejected them.
    tool_messages = []

    for tool_call in tool_calls:

        tool_messages.append(
            ToolMessage(
                content=(
                    "The human rejected this tool call. "
                    f"Human feedback: {feedback}"
                ),
                tool_call_id=tool_call["id"],
            )
        )

    return Command(
        update={
            "messages": tool_messages,
        },
        goto="coding_agent",
    )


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
    """
    Route the request according to its classified intent.
    """

    intent = state.get(
        "message_intent"
    )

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
    "human_review",
    "__end__",
]:
    """
    Decide what happens after the coding agent.

    No tool calls
        -> END

    Sensitive tool call
        -> human_review

    Only safe tool calls
        -> coding_tools
    """

    last_message = state["messages"][-1]

    tool_calls = getattr(
        last_message,
        "tool_calls",
        None,
    )

    # No tool calls means the agent has finished.
    if not tool_calls:
        return END

    # Check whether any requested tool requires approval.
    for tool_call in tool_calls:

        tool_name = tool_call["name"]

        if tool_name in SENSITIVE_TOOLS:

            print(
                "[HITL REQUIRED]",
                tool_name,
            )

            return "human_review"

    # Safe tools can execute automatically.
    return "coding_tools"


# =========================================================
# Build graph
# =========================================================

graph_builder = StateGraph(State)


# ---------------------------------------------------------
# Add nodes
# ---------------------------------------------------------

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
    "human_review",
    human_review,
)


# ToolNode executes tool calls generated by the coding LLM.
graph_builder.add_node(
    "coding_tools",
    ToolNode(CODE_TOOLS),
)


# ---------------------------------------------------------
# START -> classifier
# ---------------------------------------------------------

graph_builder.add_edge(
    START,
    "classifier",
)


# ---------------------------------------------------------
# classifier -> selected agent
# ---------------------------------------------------------

graph_builder.add_conditional_edges(
    "classifier",
    route_by_intent,
    {
        "chat_agent": "chat_agent",
        "rag_agent": "rag_agent",
        "coding_agent": "coding_agent",
    },
)


# ---------------------------------------------------------
# Chat and RAG finish immediately
# ---------------------------------------------------------

graph_builder.add_edge(
    "chat_agent",
    END,
)

graph_builder.add_edge(
    "rag_agent",
    END,
)


# ---------------------------------------------------------
# Coding-agent routing
# ---------------------------------------------------------

graph_builder.add_conditional_edges(
    "coding_agent",
    route_after_code_agent,
    {
        "coding_tools": "coding_tools",
        "human_review": "human_review",
        END: END,
    },
)


# ---------------------------------------------------------
# Tool execution -> coding agent
# ---------------------------------------------------------

graph_builder.add_edge(
    "coding_tools",
    "coding_agent",
)


# Notice:
#
# human_review does NOT need a static edge.
#
# It returns:
#
# Command(goto="coding_tools")
#
# or:
#
# Command(goto="coding_agent")
#
# depending on the human's decision.


# =========================================================
# Compile graph with memory
# =========================================================

checkpointer = InMemorySaver()

graph = graph_builder.compile(
    checkpointer=checkpointer,
)


# =========================================================
# Conversation thread
# =========================================================

# A unique thread ID identifies this conversation.
#
# IMPORTANT:
# The same thread_id must be used when resuming
# an interrupted graph.
thread_id = str(
    uuid.uuid4()
)

config = {
    "configurable": {
        "thread_id": thread_id
    }
}


# =========================================================
# Helper: print final assistant message
# =========================================================

def print_final_message(result):
    """
    Print the final message returned by the graph.
    """

    final_message = result[
        "messages"
    ][-1]

    final_content = final_message.content

    print("\nAssistant:")

    if isinstance(
        final_content,
        str,
    ):
        print(
            final_content
        )

    elif isinstance(
        final_content,
        list,
    ):

        # Some models may return structured
        # content blocks.
        for block in final_content:

            if isinstance(
                block,
                dict,
            ):
                print(
                    block.get(
                        "text",
                        str(block),
                    )
                )

            else:
                print(
                    block
                )

    else:
        print(
            str(final_content)
        )


# =========================================================
# Helper: handle human approval
# =========================================================

def get_human_decision(interrupt_data):
    """
    Display the proposed sensitive tool calls
    and collect approval/rejection from the user.

    Returns a Command(resume=...) object.
    """

    print("\n" + "=" * 50)
    print("HUMAN APPROVAL REQUIRED")
    print("=" * 50)

    question = interrupt_data.get(
        "question",
        "Approve this action?",
    )

    print(
        f"\n{question}"
    )

    tool_calls = interrupt_data.get(
        "tool_calls",
        [],
    )

    for index, tool_call in enumerate(
        tool_calls,
        start=1,
    ):

        print(
            f"\nTool #{index}"
        )

        print(
            f"Name: {tool_call['name']}"
        )

        print(
            "Arguments:"
        )

        print(
            tool_call["args"]
        )

    print(
        "\n" + "=" * 50
    )

    while True:

        approval = input(
            "Approve tool execution? [y/n]: "
        ).strip().lower()

        # -------------------------------------------------
        # APPROVE
        # -------------------------------------------------

        if approval in {
            "y",
            "yes",
        }:

            return Command(
                resume={
                    "action": "approve"
                }
            )

        # -------------------------------------------------
        # REJECT
        # -------------------------------------------------

        if approval in {
            "n",
            "no",
        }:

            feedback = input(
                "Reason / feedback: "
            ).strip()

            if not feedback:
                feedback = (
                    "The user rejected the requested action."
                )

            return Command(
                resume={
                    "action": "reject",
                    "feedback": feedback,
                }
            )

        print(
            "Please enter 'y' or 'n'."
        )


# =========================================================
# Terminal chat loop
# =========================================================

def main():

    print(
        "Agent started."
    )

    print(
        "Type 'exit' or 'quit' to stop."
    )

    print(
        f"Thread ID: {thread_id}"
    )

    while True:

        try:

            # -------------------------------------------------
            # Get user message
            # -------------------------------------------------

            user_message = input(
                "\nEnter message: "
            ).strip()

            if not user_message:
                continue

            if user_message.lower() in {
                "exit",
                "quit",
            }:
                print(
                    "Goodbye."
                )
                break


            # -------------------------------------------------
            # Initial graph input
            # -------------------------------------------------

            graph_input = {
                "messages": [
                    {
                        "role": "user",
                        "content": user_message,
                    }
                ],
                "message_intent": None,
            }


            # -------------------------------------------------
            # Run graph
            #
            # This loop is necessary because the graph may
            # pause multiple times for human approval.
            # -------------------------------------------------

            while True:

                result = graph.invoke(
                    graph_input,
                    config=config,
                )


                # ---------------------------------------------
                # Check whether the graph was interrupted
                # ---------------------------------------------

                interrupts = result.get(
                    "__interrupt__",
                    [],
                )


                # ---------------------------------------------
                # No interrupt -> graph finished
                # ---------------------------------------------

                if not interrupts:

                    print_final_message(
                        result
                    )

                    break


                # ---------------------------------------------
                # Human-in-the-loop interrupt
                # ---------------------------------------------

                interrupt_data = (
                    interrupts[0].value
                )


                # Ask human for approval.
                resume_command = (
                    get_human_decision(
                        interrupt_data
                    )
                )


                # IMPORTANT:
                #
                # On the next graph.invoke(), we do NOT send
                # the original user message again.
                #
                # We send Command(resume=...).
                #
                # The same config/thread_id is reused so
                # LangGraph resumes the paused checkpoint.
                graph_input = resume_command


        except KeyboardInterrupt:

            print(
                "\nGoodbye."
            )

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