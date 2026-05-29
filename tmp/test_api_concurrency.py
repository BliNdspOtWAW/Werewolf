import os
import time
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

API_KEY = os.getenv("API_KEY")
BASE_URL = "https://api.bltcy.ai/v1/chat/completions"
MODEL = "gpt-5.2"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

PAYLOAD = {
    "model": MODEL,
    "messages": [
        {"role": "user", "content": "只回答 OK"}
    ],
    "temperature": 0,
    "max_tokens": 10,
}

def one_request(i):
    start = time.time()
    try:
        r = requests.post(BASE_URL, headers=HEADERS, json=PAYLOAD, timeout=60)
        latency = time.time() - start
        return {
            "id": i,
            "ok": r.status_code == 200,
            "status": r.status_code,
            "latency": latency,
            "text": r.text[:120],
        }
    except Exception as e:
        latency = time.time() - start
        return {
            "id": i,
            "ok": False,
            "status": "EXCEPTION",
            "latency": latency,
            "text": repr(e),
        }

def run_test(concurrency, total_requests):
    print(f"\n=== concurrency={concurrency}, total={total_requests} ===")
    start = time.time()

    results = []
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(one_request, i) for i in range(total_requests)]
        for f in as_completed(futures):
            res = f.result()
            results.append(res)
            print(f"[{res['id']}] ok={res['ok']} status={res['status']} latency={res['latency']:.2f}s {res['text']}")

    total_time = time.time() - start
    success = sum(1 for r in results if r["ok"])
    fail = total_requests - success
    avg_latency = sum(r["latency"] for r in results) / len(results)

    print("\nSummary:")
    print(f"success: {success}/{total_requests}")
    print(f"fail: {fail}/{total_requests}")
    print(f"avg_latency: {avg_latency:.2f}s")
    print(f"total_time: {total_time:.2f}s")
    print(f"throughput: {total_requests / total_time:.2f} req/s")

if __name__ == "__main__":
    if not API_KEY:
        raise RuntimeError("请先设置环境变量 API_KEY")

    for c in [1, 2, 4, 8, 16]:
        run_test(concurrency=c, total_requests=20)