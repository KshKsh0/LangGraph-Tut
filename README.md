
# LangGraph Multi-Agent Assistant

A local AI assistant built with **LangGraph**, **LangChain**, and **Ollama** that routes user requests between specialized agents for general conversation, knowledge retrieval, and coding tasks.

## Main Features

- **Intent Classification**
  - Classifies requests into `chat`, `knowledge`, or `code`.
  - Uses structured LLM output with Pydantic.

- **Dynamic Agent Routing**
  - Uses LangGraph to route each request to the appropriate agent.

- **Retrieval-Augmented Generation (RAG)**
  - Retrieves relevant information from a local knowledge base.
  - Uses `nomic-embed-text` embeddings.
  - Uses an in-memory vector store for semantic search.

- **Coding Agent**
  - Can inspect and modify project files.
  - Supports tool calling for:
    - Listing files
    - Reading files
    - Writing files
    - Replacing code
    - Running Python tests

- **Agent-Tool Loop**
  - The coding agent can repeatedly call tools, inspect their results, and continue until the task is completed.

- **Conversation Memory**
  - Uses LangGraph's `InMemorySaver` with thread IDs to maintain conversation state.

- **Local LLM Execution**
  - Uses Ollama to run:
    - `llama3.1:8b`
    - `nomic-embed-text`

## Architecture

```text
                    User
                     |
                     v
              Intent Classifier
                     |
          +----------+----------+
          |          |          |
          v          v          v
        Chat        RAG       Coding
        Agent       Agent      Agent
          |          |          |
          |      Vector Store   |
          |          |          v
          |          |      Coding Tools
          |          |          |
          |          |          v
          |          |      Coding Agent
          |          |          |
          +----------+----------+
                     |
                    END
````

The **Chat Agent** and **RAG Agent** return responses directly.

The **Coding Agent** can enter an agent-tool loop, allowing it to perform multiple actions before returning a final response.

## RAG Workflow

```text
User Question
     |
     v
Intent Classifier
     |
     v
RAG Agent
     |
     v
Embedding + Similarity Search
     |
     v
Retrieve Relevant Documents
     |
     v
LLM + Retrieved Context
     |
     v
Grounded Response
```

The RAG agent retrieves the most relevant documents from the local knowledge base and instructs the LLM to answer only from the retrieved context.

## Coding Agent Workflow

```text
User Request
     |
     v
Coding Agent
     |
     v
Need a Tool?
   /     \
 Yes      No
  |        |
  v        v
Tool      Final
Call     Response
  |
  v
Tool Result
  |
  +-----> Coding Agent
```

This allows the coding agent to perform multi-step tasks such as:

```text
Inspect Files
     |
     v
Read Code
     |
     v
Find Problem
     |
     v
Modify Code
     |
     v
Run Tests
     |
     v
Return Result
```

## Tech Stack

* Python
* LangGraph
* LangChain
* Ollama
* Llama 3.1
* Nomic Embeddings
* Pydantic
* InMemoryVectorStore

## Installation

Install the required Python packages:

```bash
pip install langgraph langchain langchain-core langchain-ollama pydantic
```

Pull the required Ollama models:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

## Run

Start the application with:

```bash
python main.py
```

The terminal interface will start:

```text
Agent started.
Type 'exit' or 'quit' to stop.

Enter message:
```

## Example Requests

### General Chat

```text
Explain recursion to me.
```

### Knowledge Retrieval

```text
What is LangGraph?
```

### Coding Agent

```text
List the project files.
```

```text
Read the Python files, find the bug, fix it, and run the tests.
```

## What This Project Demonstrates

This project focuses on practical **LLM engineering** and **agentic AI** concepts:

* LangGraph workflows
* State management
* Conditional routing
* Intent classification
* Structured LLM outputs
* Retrieval-Augmented Generation
* Embeddings and semantic search
* Tool calling
* Agent-tool loops
* Coding agents
* Conversation checkpointing
* Local LLM inference


# Errors
### If the SSL error occure use this comand :
```bash
unset SSL_CERT_FILE
python main.py
```
