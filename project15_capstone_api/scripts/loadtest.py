"""Send N questions with C at a time, then print the speed and the answers' statuses."""
import asyncio, json, sys, time
from collections import Counter
import httpx
import numpy as np


async def run(url, key, questions, concurrency):
    sem, lat, status = asyncio.Semaphore(concurrency), [], Counter()
    async with httpx.AsyncClient(timeout=120) as client:
        async def one(q):
            async with sem:
                t = time.time()
                r = await client.post(f"{url}/ask", json={"question": q},
                                      headers={"X-API-Key": key})
                lat.append(time.time() - t)
                status[r.json().get("status", r.status_code)] += 1
        t0 = time.time()
        await asyncio.gather(*(one(q) for q in questions))
        wall = time.time() - t0
    return {"n": len(questions), "concurrency": concurrency,
            "per_second": len(questions) / wall,
            "p50_ms": 1000 * float(np.percentile(lat, 50)),
            "p95_ms": 1000 * float(np.percentile(lat, 95)),
            "statuses": dict(status)}


if __name__ == "__main__":
    url, key, n, c = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    exam = [e["question"] for e in json.load(open("tests/exam.json"))]
    qs = (exam * (n // len(exam) + 1))[:n]
    print(json.dumps(asyncio.run(run(url, key, qs, c))))
