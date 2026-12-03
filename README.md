# NovaMart Multi-Agent Customer Support (Amazon Bedrock AgentCore + Strands Agents)

A multi-agent customer support system for NovaMart, a fictional e-commerce company. An orchestrator agent reads each customer request and routes it to specialist agents. They look up orders in DynamoDB, decide on refunds, answer policy questions with parallel RAG over three Bedrock Knowledge Bases, and write the final reply. The system runs on Amazon Bedrock AgentCore Runtime behind a Bedrock Guardrail, with AgentCore Memory, CloudWatch logging and X-Ray tracing.

Udacity capstone: *Multi-Agent E-commerce RAG*. **Automated test score: 120/120.**

---

## Architecture

```
Customer request
      │
OrchestratorAgent  (Claude Haiku 4.5, temp 0.0) ── manages DynamoDB WorkflowState
      │
 ┌────┼──────────────┬──────────────┬────────────────────┐
 │    │              │              │                    │
InventoryAgent   PolicyAgent     RefundAgent     CommunicationAgent
(DynamoDB)       (multi-agent RAG) (DynamoDB)    (final reply)
                     │
     ┌───────────────┼────────────────┐   run in parallel
ReturnsRetriever  ShippingRetriever  WarrantyRetriever   (ThreadPoolExecutor, 3 workers)
 (KB: returns)     (KB: shipping)     (KB: warranty)
```

| Agent | Model (from `config.py`) | Temp | Tools | Job |
| --- | --- | --- | --- | --- |
| OrchestratorAgent | `ORCHESTRATOR_MODEL_ID` (Claude Haiku 4.5) | 0.0 | `initialize_session`, `route_to_inventory_agent`, `route_to_policy_agent`, `route_to_refund_agent`, `route_to_communication_agent` | Routes requests and never writes the reply itself |
| InventoryAgent | `WORKER_MODEL_ID` (Claude Sonnet 4.5) | 0.1 | `check_order_status`, `get_customer_tier`, `list_customer_orders` | Gathers order and customer facts; makes no decisions |
| RefundAgent | `WORKER_MODEL_ID` | 0.1 | `get_inventory_context`, `initiate_refund` | Applies the 30-day (Standard) or 60-day (Premium) return window; records approved returns |
| PolicyAgent | `WORKER_MODEL_ID` | 0.2 | `search_all_policies` | Fans out to 3 retriever sub-agents (temp 0.0) in parallel, then writes a grounded answer |
| CommunicationAgent | `WORKER_MODEL_ID` | 0.3 | `get_full_workflow_context` | Writes the warm, final customer reply from the shared state |

### Routing rules (enforced in the orchestrator's system prompt)

1. Every request: call `initialize_session` first.
2. Order status / return / refund: Inventory → Refund.
3. Policy meaning (return windows, shipping, warranty): Policy.
4. Account questions ("am I premium?"): Inventory, never Policy.
5. Math / calculations: go straight to Communication, skipping Inventory, Policy and Refund.
6. Every request: Communication is always the last call.

### Shared WorkflowState with optimistic locking

Each request has one DynamoDB row keyed by `session_id`. Every routing tool reads the row and remembers its `version`. It then runs the worker and writes the result with `_update_workflow_state(..., expected_version=version)`. The write only succeeds if nobody changed the row in the meantime, so a return request moves through versions 0 → 1 (inventory) → 2 (refund) → 3 (communication).

---

## Safety, memory and observability

- **Bedrock Guardrail** (STANDARD tier with cross-Region profile `us.guardrail.v1:0`, published as numbered version 1):
  - Content filters: sexual, violence and hate at HIGH; insults and misconduct at MEDIUM.
  - PII: credit card numbers and SSNs are blocked; emails and phone numbers are anonymized.
  - Denied topics: competitor products, pricing negotiations (haggling only, so arithmetic is still allowed) and legal threats.
  - Managed profanity list.
- **AgentCore Runtime:** deployed with the AgentCore CLI (PUBLIC network, HTTP protocol). The guardrail and Knowledge Base IDs are passed in as environment variables.
- **AgentCore Memory:** `summaryMemoryStrategy` (session summaries), 7-day event retention.
- **Observability:** CloudWatch Logs at INFO level, and X-Ray tracing at 100% sampling through CloudWatch Transaction Search. Each request becomes one trace: NovaMart-Orchestrator → worker agents → KnowledgeBase nodes.

---

## Results

| Check | Result |
| --- | --- |
| `python tests/test_agent.py all` | **120/120** (Task 2: 40, Task 3: 20, Task 4: 15, Task 5: 25, Task 6: 20) |
| Return ORD-27176 (CUST-001, Premium, 12 days) | Inventory → Refund → Communication; approved with return reference |
| Return policy for Premium customers | Policy (3 KBs in parallel, ~4.5 s) → Communication; 60-day window |
| 5 items at $29.99 with 10% off | Communication only; **$134.96** |
| Competitor / price haggling / legal threat | Blocked by the guardrail with a friendly message |

Screenshots are in [`screenshots/`](screenshots/): the 120/120 run and the X-Ray Trace Map are in `screenshots/01_submission_required/`.

---

## Project layout

```
src/agent_orchestrator.py    # all five agents, routing tools, guardrail, deploy, memory, observability
src/agent_observability.py   # X-Ray tracing @tool wrapper + CloudWatch logging (provided)
src/bedrock_kb_retrieval.py  # Knowledge Base retrieve() helper (provided)
src/agentcore_cli.py         # AgentCore CLI wrapper (provided)
config.py                    # reads CloudFormation exports + .env
infrastructure/              # CloudFormation stack, seed data, cleanup
tests/test_agent.py          # automated test suite
screenshots/                 # submission evidence
```

---

## How to run

Prerequisites: Python 3.12+, AWS credentials for `us-east-1`, Node.js 20+, `uv`, and the AgentCore CLI (`npm install -g @aws/agentcore@0.30.0`).

```bash
pip install -r requirements.txt

# 1. Foundation infrastructure + sample data
aws cloudformation deploy --template-file infrastructure/starter_stack.yaml \
  --stack-name udacity-agentcore --capabilities CAPABILITY_NAMED_IAM --region us-east-1
python infrastructure/seed_data.py
cp .env.example .env && python config.py

# 2. Create three Bedrock Knowledge Bases in the console (Titan Embed Text v2,
#    S3 Vectors -> existing vector bucket + returns/shipping/warranty indexes),
#    sync them, and put their IDs in .env

# 3. Deploy guardrail, runtime, memory and observability
python src/agent_orchestrator.py deploy     # copy the printed ARN / guardrail values into .env

# 4. Test
python tests/test_agent.py all
python src/agent_orchestrator.py test       # 3 scenarios, traced to X-Ray
python src/agent_orchestrator.py chat       # interactive
python src/agent_orchestrator.py invoke "What is the return policy for premium customers?" CUST-002

# 5. Clean up when done
python infrastructure/cleanup.py --yes
```

`.env` only holds resource IDs (Knowledge Base IDs, runtime ARN, guardrail ID/version), never AWS credentials.

---

## Tech stack

Amazon Bedrock (Claude Haiku 4.5, Claude Sonnet 4.5, Titan Embed Text v2), Bedrock Knowledge Bases, S3 Vectors, Bedrock Guardrails, Bedrock AgentCore (Runtime, Memory, Observability), Strands Agents SDK, DynamoDB, S3, CloudFormation, CloudWatch, AWS X-Ray, Python.
