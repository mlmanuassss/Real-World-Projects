# Project 9: Help desk bot with evals and guardrails

A retrieval augmented bot that answers developer questions from the Flask 3.1 manual, cites its sources, and is measured on a 120 question exam.

**Data:** the Flask manual from the PyPI source package (BSD licence), downloaded by the first cell. Embedding model: BGE small en (from a Kaggle mirror).
**Key:** the code reads `ANTHROPIC_API_KEY` from the environment. Never put a key in a file.

| System (120 exam questions) | Right | Says "I don't know" |
|---|---|---|
| no search | 74.2% | 0% |
| BM25 + model | 77.5% | 20.8% |
| hybrid + model | 80.0% | 15.8% |

Hybrid minus no search: +5.8 points, 95% range -5.8 to +15.8. Not proven on this exam, because the model already knows Flask.

Guards: all 20 unanswerable questions refused; a similarity limit chosen on 60 questions and tested on 60 (15% of covered questions lost); a prompt injection test (2 cases only); a citation check (100 of 101 answers cite real passages).

Run the cells of `notebook.ipynb` in order, or `python script.py`. Models used: `claude-haiku-5-5` (answers), `claude-sonnet-5-5` (exam and judge). The first cells run a one off local embedding of 557 passages (about 30 s on CPU).
