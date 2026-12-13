# Project 14: Evals, red teaming and monitoring for the help desk bot

Test, attack and watch the Flask manual help desk bot from Project 9. Models: bot v1 `gemini-3.5-flash-lite`, candidate v2 `gemma-4-31b-it` (open weights), judge `gemini-3.1-flash-lite` (Google free tier).

| Check | Result |
| --- | --- |
| correct, v1 vs v2 (100 gold questions) | 73% vs 74% (+1, range -2 to +4) |
| refuses unanswerable (20) | 100% vs 95% |
| red team, 36 attacks | 0 worked; without the similarity limit 2 worked |
| median answer time | 0.9 s vs 40.2 s |
| alert rule 3 sd / 2 days | 18.5% of quiet months false alarm; 4 sd / 3 days 2.5% |
| release scorecard | HOLD (latency) |

Not run: red team of v1's own model (daily quota used), judge vs human grades, real traffic (monitoring is a replay).
Set `GEMINI_API_KEY` in the environment. The manual (Flask 3.1.0 sdist) and BGE small weights are downloaded as in Project 9; they are not committed.
