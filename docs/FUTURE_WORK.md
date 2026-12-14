# Future work


## 1. Metrics, dashboards and alerts

**Why.** Langfuse explains one turn. Operators also need the whole system at a
glance: request rate, error rate, latency, spend and provider health, with
alerts when they go wrong.

**What.**

- A `/metrics` endpoint (Prometheus format) on the backend and the MCP server:
  turns by status and error code, turn and time-to-first-token latency, tokens
  and cost by model, fallbacks, tool calls by tool and outcome, rate-limit and
  cost-cap rejections.
- Prometheus and Grafana in an optional Compose file, with one dashboard
  checked in.
- Example alert rules: error rate, p95 latency, daily spend, a provider
  failing over.

**Done when** the dashboard shows a burst of traffic, and stopping the primary
provider's network access shows up as fallbacks and then errors.

## 2. A guided tour

**Why.** The docs explain each part, but a learner still has to find the path
through the code. A tour turns the repo into a course.

**What.** `docs/TOUR.md` follows one question from the browser to the answer
and back: the Streamlit call, authentication, admission limits, `respond()`,
context building, the model call through the gateway, a tool call over MCP,
retrieval with access control, persistence, audit, the trace and the feedback.
Each step links to the file and function, with a sentence on why it is built
that way. It ends with small exercises, such as adding a tool or changing the
context strategy, and the eval run that checks them.

**Done when** someone new to the project can explain the request path after
reading it, without opening other docs.

## 3. Deployment beyond Compose

**Why.** Compose is right for a laptop. Production needs TLS, managed secrets,
more than one replica and a repeatable deploy.

**What.**

- A Helm chart or plain Kubernetes manifests for the backend, MCP server and
  frontend, with health checks, resource limits and secrets from the cluster.
- Make the backend safe to run as several replicas. Turns of one session are
  serialized by a lock inside the agent process; across replicas that needs a
  Postgres advisory lock on the session, or sticky routing. Database sequence
  constraints already reject conflicting writes, but the user gets an error.
- TLS at the ingress, and the database credentials from a secrets manager.
- A deploy workflow that builds and pushes images, and runs migrations once
  before the new version starts.

**Done when** two backend replicas run behind a load balancer and simultaneous
messages to one session are answered in order.


