# LangGraph concepts

LangGraph is a library for building stateful, multi-step LLM applications as graphs.

## State

A graph shares a single state object between its nodes. The state is usually a `TypedDict` or a Pydantic model. Each node returns a partial update, and LangGraph merges it into the state. Fields can declare a **reducer** (for example `operator.add`) so that updates are appended instead of overwritten, which is how a trace of steps is accumulated.

## Nodes and edges

Nodes are plain Python functions. Edges define the order of execution. A **conditional edge** calls a routing function that inspects the state and returns the name of the next node, which is how branching and loops such as "grade the documents, and rewrite the query if they are irrelevant" are modelled.

## Compiling and running

`StateGraph.compile()` validates the graph and returns a runnable. Calling `invoke` with an initial state executes the graph until it reaches `END` and returns the final state. Compiled graphs can also stream intermediate updates and support checkpointers for persistence and human-in-the-loop workflows.

## Why use a graph instead of a chain

A chain is a fixed sequence. A graph allows cycles and branches, so an agent can decide at runtime to retry, route to a different tool, or stop early.
