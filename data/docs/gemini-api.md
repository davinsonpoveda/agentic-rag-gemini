# Using Gemini from Python

The `google-genai` SDK is the unified client for Gemini. The same code can talk to the Gemini Developer API with an API key, or to Vertex AI with Application Default Credentials, by changing how the client is constructed.

## Free tier

The Gemini Developer API offers a free tier that is enough for prototypes and demos. It is rate limited, so production code should retry requests that fail with HTTP 429 using exponential backoff. Quotas and available models change over time, so check the official pricing page.

## Embeddings

Embedding models turn text into vectors. For retrieval, use the `RETRIEVAL_DOCUMENT` task type when embedding documents and `RETRIEVAL_QUERY` for user questions. The output dimensionality can be reduced, and vectors should be normalised when it is smaller than the model's native size.

## Structured output

Passing a Pydantic model as the response schema together with the JSON mime type makes the model return data that can be validated directly. This is useful for routing and grading decisions inside an agent.
