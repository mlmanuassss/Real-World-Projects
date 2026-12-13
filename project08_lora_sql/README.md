# Project 8: Teaching a Small LLM with LoRA

Qwen2.5 0.5B Instruct (Apache 2.0) tuned with LoRA (rank 16, 8.8M of 503M weights) to write SQLite queries for Spider (Yu et al., EMNLP 2018, CC BY-SA 4.0). Scored by running the query and comparing rows. All on CPU; training 2,400 questions took 65 minutes. The first cell downloads data and weights from Kaggle (neither is stored here).

| Method (250 test questions, unseen databases) | right | queries that do not run |
|---|---|---|
| Original model, zero shot | 20.4% | 62.8% |
| Original model + 3 worked examples | 28.0% | 54.8% |
| LoRA tuned | 40.0% | 38.8% |

LoRA minus zero shot +19.6 points (95% range 13.2 to 25.6); minus 3 examples +12.0 (5.6 to 18.4). Validation accuracy by step: 0: 28%, 100: 22%, 200: 23%, 400: 36%, 600: 46% (still rising). Adapter 17.7 MB. Limits: execution match can pass by luck and fails on column order; 40% is not production quality; the demo only runs SELECT.
