# Munder Difflin Multi-Agent System Reflection


## System overview
This solution implements a simple 4-agent workflow using smolagents. The goal is to process customer paper supply requests, check inventory, generate a quote, finalize fulfillable sales, and record the outcome in test_results.csv.


## Agent workflow
The system uses an orchestrator_agent implemented as a smolagents CodeAgent. The orchestrator receives each customer request and delegates work to three managed worker agents: inventory_agent, quoting_agent, and sales_agent. The inventory_agent checks requested items, stock availability, supplier delivery timing, and fulfillment blockers. The quoting_agent supports quote generation using deterministic quote calculations and historical quote lookup. The sales_agent records fulfillable orders, stock orders, and finance updates.

The Python system wrapper remains intentionally thin. It prepares the customer task for the orchestrator, calls orchestrator_agent.run(), validates the final result, and writes the required output fields to test_results.csv. The main request flow and delegation decisions happen through the orchestrator agent and its managed worker agents rather than through a hard-coded Python sequence.


## Request processing
For each row in quote_requests_sample.csv, the system sends the customer request, request date, job, and event context to the orchestrator. The orchestrator delegates to the inventory worker to assess feasibility, then uses the quoting worker to generate the quote information. If the inventory result shows the request can be fulfilled, the orchestrator delegates to the sales worker to record the appropriate transactions. The final result includes whether the request was fulfilled, the quote total, a customer-facing response, and transaction information for test_results.csv.

Deterministic helper functions and tools are still used for stable business logic such as request parsing, quote math, inventory checks, supplier timing, fulfillment blockers, and transaction creation. This keeps the outputs consistent while still allowing the orchestrator agent to manage the multi-agent workflow.


## Evaluation results
The full sample file was processed and saved to test_results.csv. The observed results were:

* 20 out of 20 sample rows processed
* 8 fulfilled requests
* 12 unfulfilled requests
* 8 requests changed the cash balance
* Not all requests were fulfilled
* No final Python traceback prevented the script from completing

These results satisfy the rubric expectations that at least 3 requests change cash balance, at least 3 quote requests are fulfilled, and not all requests are fulfilled.


## Strengths
The implementation keeps the four agent roles clear and uses smolagents for actual multi-agent delegation. The orchestrator agent coordinates the request flow, while the worker agents focus on inventory, quoting, and sales responsibilities. The implementation also keeps deterministic business rules inside tools and helper functions, which helps preserve stable pricing, inventory, fulfillment, and transaction behavior.

The code is modular and documented with docstrings across the student-written section. The final customer responses are concise and business-facing: fulfilled responses include quote and fulfillment information, while unfulfilled responses explain why the request could not be completed without exposing internal margins or raw system details.


## Future improvements
First, the request parsing could be improved with a more robust item and quantity extraction step, especially for unusual wording, mixed units, or requests that mention paper sizes indirectly.

Second, the inventory strategy could be improved by separating customer delivery deadlines from supplier restocking decisions. A future version could offer partial fulfillment, alternative items, or a later delivery date instead of simply rejecting difficult requests.

Third, the quoting logic could use more of the historical quote data to tune discounts by customer type, event type, and order size while still avoiding exposure of internal margins.

Fourth, the managed-agent handoff format could be made even more structured so each worker always returns machine-readable results before explanatory text. This would reduce the chance of the orchestrator over-interpreting worker summaries.
