# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation combines a language model with an external knowledge base. Instead of relying only on what the model memorised during training, the system first retrieves relevant passages and then asks the model to answer using them.

## The pipeline

1. **Ingestion**: documents are split into chunks, each chunk is converted into an embedding vector, and the vectors are stored in a vector index.
2. **Retrieval**: the user question is embedded with the same model and the closest chunks are found using cosine similarity.
3. **Generation**: the retrieved chunks are placed in the prompt and the model writes an answer grounded in them, citing its sources.

## Why chunking matters

Chunks that are too large dilute the signal and waste context window; chunks that are too small lose meaning. Splitting on paragraph boundaries with a small overlap between neighbouring chunks is a robust default.

## Agentic RAG

A plain RAG pipeline always retrieves and always answers. An agentic RAG system adds decisions: it can skip retrieval for small talk, grade whether the retrieved context is relevant, rewrite the query and retry when it is not, and admit when the knowledge base has no answer. These loops are naturally expressed as a graph.
