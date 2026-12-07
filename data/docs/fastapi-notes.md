# FastAPI notes

FastAPI is a Python web framework built on Starlette and Pydantic. It generates an OpenAPI schema and interactive documentation (Swagger UI at `/docs`) automatically from type hints.

## Validation

Request bodies are declared as Pydantic models. Invalid input is rejected with a `422` response before the endpoint code runs, so handlers can trust their inputs.

## Sync and async endpoints

Endpoints declared with `async def` run on the event loop and must not block. Endpoints declared with plain `def` run in a threadpool, which is the right choice when calling synchronous libraries such as an LLM SDK.

## Dependency injection

`Depends` lets endpoints declare what they need, such as a service object or a database session. In tests, dependencies and application state can be replaced with fakes, which keeps tests fast and offline.

## Lifespan

Start-up and shutdown logic lives in a lifespan context manager. It is the place to create expensive shared resources such as clients and indexes.
