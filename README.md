# Munder Difflin Multi-Agent System

A multi-agent operations workflow for a fictional paper-supply company. The system receives customer quote requests, checks inventory, generates quotes, records fulfillable sales, and produces financial/reporting outputs.

```mermaid
flowchart TD
    A[Customer quote request<br/>quote_requests_sample.csv] --> B[orchestrator_agent<br/>CodeAgent]

    B --> C[inventory_agent<br/>ToolCallingAgent]
    B --> D[quoting_agent<br/>ToolCallingAgent]
    B --> E[sales_agent<br/>ToolCallingAgent]

    C --> C1[inventory_decision_report<br/>stock, supplier timing, blockers]
    D --> D1[quote_request_report<br/>quote math + quote history]
    E --> E1[sales_activity_report<br/>sales + stock transactions]

    C1 --> F[(SQLite database<br/>inventory, quotes, transactions)]
    D1 --> F
    E1 --> F

    F --> G[Financial report<br/>cash + inventory value]
    B --> H[Customer-facing response]
    H --> I[outputs/test_results.csv]
```

## Project overview

This project demonstrates an agentic business workflow using `smolagents`. The system is designed around a four-agent pattern:

- **Orchestrator agent**: coordinates the full workflow and delegates work to specialized agents.
- **Inventory agent**: checks item availability, stock constraints, supplier timing, and fulfillment blockers.
- **Quoting agent**: calculates quote totals and references historical quote context.
- **Sales agent**: records approved customer sales and stock-order transactions, then updates financial status.

The implementation keeps deterministic business logic inside Python tools and helper functions while using the orchestrator agent to manage multi-agent delegation.

## What the system does

For each customer request, the workflow:

1. Parses the requested paper products and quantities.
2. Checks whether the request can be fulfilled from current or reorderable inventory.
3. Generates a quote using item prices, subtotal logic, and discount rules.
4. Records transactions only when fulfillment is approved.
5. Updates financial state, including cash balance and inventory value.
6. Writes a structured response to `outputs/test_results.csv`.

## Tech stack

- Python
- smolagents
- OpenAI-compatible chat model endpoint
- pandas
- SQLAlchemy
- SQLite
- python-dotenv

## Repository structure

```text
munder-difflin-multi-agent-system/
├── README.md
├── project_starter.py
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   ├── quote_requests.csv
│   ├── quote_requests_sample.csv
│   └── quotes.csv
├── outputs/
│   └── test_results.csv
└── docs/
    └── reflection_report.md
```

## How to run locally

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file from the example:

```bash
cp .env.example .env
```

Then add your API key:

```bash
UDACITY_OPENAI_API_KEY=your_api_key_here
```

Run the scenario processor:

```bash
python project_starter.py
```

The script initializes a local SQLite database, processes the sample quote requests, and writes updated results to:

```text
outputs/test_results.csv
```

> Note: the submitted course version uses Udacity's OpenAI-compatible Vocareum endpoint. To run this outside the Udacity environment, update the `OpenAIServerModel` configuration in `project_starter.py` for your own model provider and credentials.

## Sample results

The included `outputs/test_results.csv` captures a completed run over 20 sample requests:

- 20 sample requests processed
- 8 requests fulfilled
- 12 requests not fulfilled
- 8 requests changed the cash balance
- Final outputs include quote totals, fulfillment status, cash balance, inventory value, and a customer-facing response

## Design notes

The project intentionally separates coordination from deterministic business logic:

- The **orchestrator** decides how to coordinate the workflow.
- The **worker agents** handle specialized parts of the business process.
- The **tools** preserve reliable calculations for pricing, inventory, transaction records, and financial reports.

This makes the system easier to debug than a fully free-form agent while still demonstrating meaningful multi-agent delegation.

## Future improvements

Potential extensions include:

- More robust item and quantity extraction for ambiguous customer language.
- Partial fulfillment and alternative-item recommendations.
- More nuanced quote generation using customer type, event type, and historical pricing patterns.
- More strongly typed worker outputs using schemas instead of text-based managed-agent handoffs.
- A lightweight UI for reviewing requests, agent decisions, and financial impact.

## Udacity disclosure / attribution

This project was completed as part of Udacity's Agentic AI Nanodegree. The business scenario, starter data, and baseline helper functions were provided by Udacity. The multi-agent implementation, orchestration logic, documentation, and GitHub portfolio presentation were adapted for my portfolio.
