import os
import argparse
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uvicorn


def create_app() -> FastAPI:
    app = FastAPI(title="vLLM Server", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch text generation server (vLLM or Transformers)")
    parser.add_argument("--model", type=str, default=os.getenv("MODEL", "mistralai/Mistral-7B-Instruct-v0.3"), help="HF model repo id or local path")
    parser.add_argument("--host", type=str, default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument("--tensor-parallel-size", type=int, default=int(os.getenv("TP", "1")))
    parser.add_argument("--dtype", type=str, default=os.getenv("DTYPE", "auto"))

    parser.add_argument("--openai", action="store_true", help="Serve OpenAI-compatible routes (/v1/*)")
    parser.add_argument("--simple", action="store_true", help="Serve simple /generate endpoint instead of OpenAI routes")
    parser.add_argument("--backend", choices=["vllm", "hf"], default=os.getenv("BACKEND", "hf"), help="Backend engine: vllm (GPU) or hf (CPU-friendly)")

    args = parser.parse_args()

    if args.openai and args.simple:
        raise SystemExit("Choose either --openai or --simple (not both)")

    if args.backend == "vllm" and args.openai:
        # Defer heavy import until needed
        from vllm.entrypoints.openai.api_server import run_server

        run_server(
            host=args.host,
            port=args.port,
            model=args.model,
            tensor_parallel_size=args.tensor_parallel_size,
            dtype=args.dtype,
        )
        return

    # Simple REST server with /generate endpoint
    app = create_app()

    if args.backend == "vllm":
        from vllm import LLM, SamplingParams
        generator = LLM(
            model=args.model, 
            tensor_parallel_size=args.tensor_parallel_size, 
            dtype=args.dtype,
            max_model_len=4096,  # Limit model length for CPU
            max_num_batched_tokens=4096,  # Match max_model_len
            enforce_eager=True,  # CPU-friendly
            disable_sliding_window=True,  # Fix for Phi-3
        )

        def generate_text(prompt: str, max_tokens: int, temperature: float, top_p: float, stop: Optional[list[str]]):
            sampling_params = SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop)
            outputs = generator.generate([prompt], sampling_params=sampling_params)
            return outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
    else:
        # HF transformers CPU-friendly path
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:
            raise SystemExit(
                "CPU backend requires optional deps. Install with: `uv pip install -e .[cpu]`\n"
                "If torch build for your Python isn't available, use Python 3.12 or 3.11."
            ) from exc

        device = torch.device("cpu")
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, device_map=None)
        model.to(device)
        model.eval()

        def generate_text(prompt: str, max_tokens: int, temperature: float, top_p: float, stop: Optional[list[str]]):
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            generation = model.generate(
                **inputs,
                do_sample=temperature > 0.0,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )
            text = tokenizer.decode(generation[0], skip_special_tokens=True)
            return text[len(prompt):] if text.startswith(prompt) else text

    @app.post("/generate")
    async def generate(payload: dict) -> JSONResponse:
        prompt: str = payload.get("prompt", "")
        max_tokens: int = int(payload.get("max_tokens", 256))
        temperature: float = float(payload.get("temperature", 0.7))
        top_p: float = float(payload.get("top_p", 0.95))
        stop: Optional[list[str]] = payload.get("stop")

        if not prompt:
            return JSONResponse(status_code=400, content={"error": "prompt is required"})

        text = generate_text(prompt=prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop)

        return JSONResponse(content={
            "model": args.model,
            "prompt": prompt,
            "text": text,
            "backend": args.backend,
        })

    @app.post("/generate/stream")
    async def generate_stream(payload: dict):
        from fastapi.responses import StreamingResponse
        import json
        
        prompt: str = payload.get("prompt", "")
        max_tokens: int = int(payload.get("max_tokens", 256))
        temperature: float = float(payload.get("temperature", 0.7))
        top_p: float = float(payload.get("top_p", 0.95))
        stop: Optional[list[str]] = payload.get("stop")

        if not prompt:
            return JSONResponse(status_code=400, content={"error": "prompt is required"})

        def generate_streaming():
            try:
                if args.backend == "vllm":
                    from vllm import SamplingParams
                    sampling_params = SamplingParams(
                        max_tokens=max_tokens, 
                        temperature=temperature, 
                        top_p=top_p, 
                        stop=stop
                    )
                    # For vLLM, we'll simulate streaming by generating and chunking
                    full_text = generate_text(prompt=prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop)
                    # Split into words for streaming effect
                    words = full_text.split()
                    for i, word in enumerate(words):
                        yield f"data: {json.dumps({'token': word + ' ', 'finished': False})}\n\n"
                        if i % 3 == 0:  # Small delay every few words
                            import time
                            time.sleep(0.05)
                else:
                    # For Transformers backend, simulate streaming
                    full_text = generate_text(prompt=prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop)
                    for i, char in enumerate(full_text):
                        yield f"data: {json.dumps({'token': char, 'finished': False})}\n\n"
                        if i % 10 == 0:  # Small delay for streaming effect
                            import time
                            time.sleep(0.01)
                
                # Send final message
                yield f"data: {json.dumps({'token': '', 'finished': True})}\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"

        return StreamingResponse(
            generate_streaming(),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()


