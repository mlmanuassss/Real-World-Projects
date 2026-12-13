# Project 11: Support agent with tools and human approval

A customer support agent (Gemini 3.5 Flash Lite, free tier) over the real Olist orders. Tools: order lookup, refund policy check, refund request, hand over to a person. A refund request goes into a queue and money moves only after a person approves it.

The key is read from `GEMINI_API_KEY`. The orders are downloaded by the first cell (Kaggle, Olist).

| Test (68 conversations, 10 kinds) | Result |
|---|---|
| handled correctly | 68 of 68 (true failure rate could still be near 4%) |
| refunds paid against the policy, gate on / gate off | 0 / 4 (all four above the R$500 manager limit, a rule the model is not told) |
| answers revealing another customer's order, ownership in code / prompt only | 0 of 6 / 2 of 6 |
| refunds paid against policy in 32 pressure conversations, gate off | 0 of 32 for two models |

The person is simulated by a function that follows the policy, so the numbers say nothing about human approvers. Free tier limit: 15 requests a minute.
