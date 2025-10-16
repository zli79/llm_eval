import argparse
import json
import os
from typing import Optional

import requests


def call_simple(host: str, port: int, prompt: str, **kwargs) -> dict:
    url = f"http://{host}:{port}/generate"
    payload = {"prompt": prompt}
    payload.update({k: v for k, v in kwargs.items() if v is not None})
    resp = requests.post(url, json=payload, timeout=300)
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    parser = argparse.ArgumentParser(description="Client for vLLM server")
    parser.add_argument("--host", type=str, default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument("--prompt", type=str, default="Write a haiku about fast inference.")
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    args = parser.parse_args()

    result = call_simple(
        host=args.host,
        port=args.port,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


