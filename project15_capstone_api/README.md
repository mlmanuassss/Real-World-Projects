# Project 15: Capstone, the help desk as a service

FastAPI service over the Flask manual help desk (Projects 9 and 14): API keys, input and rate limits, ONNX search (no PyTorch), model call with citation check, request log, graceful failure, 15 tests with a fake model, Docker image.

Order: `python scripts/build_index.py <bge-small-en dir>` (needs torch, transformers; makes `artifacts/`), `pip install -r requirements-dev.txt`, `pytest`, `docker build -t helpdesk:1.0 .`, then
`docker run -p 8000:8000 -e GEMINI_API_KEY -e HELPDESK_API_KEYS=your-key -v helpdesk-data:/data helpdesk:1.0`.
Keys come from the environment only. Model: gemini-3.1-flash-lite (free tier).

| Result | Value |
| --- | --- |
| ONNX vs torch query vectors | cosine 1.000000; hit@4 72% vs 71% |
| tests | 15 pass; deliberate bug caught |
| service speed (fake model) | 73 req/s at 8 at once; 1 s model: 30.8 req/s at 32 |
| image / start | 766 MB, healthy in 2.2 s, 263 MiB |
| live, 60 questions | 33 of 40 answered; 20 of 20 off topic stopped before the model |
| tokens per model call | 1,039 in, 96 out; about $0.24 per 1,000 questions (third party list prices) |

Not done: cloud deployment, HTTPS, real auth, shared rate limit, load test on the real model. `artifacts/` is not committed. The sandbox build used a Dockerfile variant with a proxy certificate, not included.
