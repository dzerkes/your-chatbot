# Async in the chatbot and backend

**One FastAPI worker keeps an Agent alive across requests. Each chat request opens its own event stream.** Closing a stream releases that turn’s resources. Shutting down the worker releases the shared resources.

## Where the two startup yields connect

[FastAPI lifespan](../../backend/app/main.py) calls [build_chatbot](../../chatbot/src/chatbot/app.py) through the default `chatbot_factory`.

```text
FastAPI lifespan                         build_chatbot(settings)
────────────────                         ───────────────────────
Enter chatbot_factory(configured) ─────► Open AsyncExitStack
                                         Register cleanup as resources open
Receive chatbot ◄─────────────────────── yield Agent(...)  ← pauses here
Enter score_exporter(…, chatbot.store)
Set application.state.runtime
yield  ← FastAPI serves requests         Stack stays open
  ⋮
Graceful shutdown
Clear application.state.runtime
Exit score_exporter
Exit chatbot context ──────────────────► Resume after yield
                                         Exit stack and run cleanup
```

- **Why `yield Agent(...)`?** The caller gets the agent while execution stays inside the stack. Returning from an ordinary async factory inside that block would close the pool and providers before the caller could use them.
- **Why does the backend use a bare `yield`?** It has already stored the agent in [Runtime](../../backend/app/deps.py). The yield marks the point where FastAPI can begin serving requests.
- **Why this order?** The [score exporter](../../chatbot/src/chatbot/feedback.py) uses the chatbot’s store. It exits first so its background task can stop while the database is still available.

## What the stack owns

| In `build_chatbot()` | Happens now | Happens on exit |
|---|---|---|
| `stack.push_async_callback(tracing.aclose)` | Save the method reference. No parentheses or `await` here. | Call and await `tracing.aclose()`. |
| `await stack.enter_async_context(PostgresStore(settings))` | Await [pool opening](../../chatbot/src/chatbot/store/postgres.py) and return the store. | Await the store’s `__aexit__()` to close the pool. |
| `await open_local_tools(settings, stack)` | [Local tools](../../chatbot/src/chatbot/tools/local.py) register their resources on the same stack. | Release them before the store and providers. |

Cleanup runs in **reverse registration order**. With local tools and summarization enabled, the order is:

```text
Summary provider → SearchDocs → QueryProjects → PostgresStore → Primary gateway → Tracing
```

- **Partial startup failure:** If opening the store fails, the gateway and tracing callbacks are already registered. A context manager whose entry fails must clean up its own partial setup.
- **Shared pool:** Memory and audit borrow `store.pool`. Only the store closes it.
- **MCP mode:** [McpToolset](../../chatbot/src/chatbot/tools/mcp_client.py) opens a session for tool discovery and closes it during startup. Its stack exit currently does nothing.

## Follow one message

```text
Streamlit API client
  │  POST /sessions/{session_id}/chat
  ▼
FastAPI chat route ── reads runtime.chatbot
  │
  ▼
Agent.respond() ── acquires the session lock, starts tracing
  │
  ▼
Agent._respond() ── loads history, streams the model, runs tools, saves the turn
  │
  │  TextDelta, ToolCallStarted, ToolCallFinished, TurnCompleted or TurnFailed
  ▼
Route’s events() ── formats each event as a server-sent event (SSE)
  │
  ▼
Streamlit API client
```

[Client](../../frontend/api_client.py) · [Chat route](../../backend/app/routes/chat.py) · [Agent](../../chatbot/src/chatbot/agent.py)

| Debugging clue | What it means |
|---|---|
| `yield event` fires repeatedly | Each iteration forwards one event. The startup yields above each happen once per context. |
| Two requests target the same session | The second waits for the first stream to release its lock. Locks are local to one Agent instance. Different sessions can overlap. |
| Text appears before `TurnCompleted` | Text streams during generation. The agent saves the turn before emitting the completion event. |
| The client disconnects mid-turn | `ChatStreamResponse` closes the iterator on the task that opened the logging and tracing contexts. Nested `aclosing()` blocks propagate closure. The agent attempts to save an interrupted turn under a cancellation shield. |

## Why the CLI looks different

```text
Web UI → FastAPI lifespan → async with chatbot_factory(...) ─┐
                                                            ├─► build_chatbot()
Terminal → chat() → runner.run(stack.enter_async_context(...)) ┘
```

[cli.py](../../chatbot/src/chatbot/cli.py) keeps blocking `input()` on the main thread so Ctrl+C can interrupt it. Its synchronous `chat()` reuses one event loop through `asyncio.Runner`. The loop pauses between calls while the terminal waits for input. The outer stack keeps the chatbot alive across those calls, and `finally` runs `runner.run(stack.aclose())` before the runner closes.

**Breakpoint tip:** For a UI request, break in the route’s `events()` and then `Agent.respond()`. A breakpoint at `yield Agent(...)` fires during worker startup. Restart the worker to see it again.
