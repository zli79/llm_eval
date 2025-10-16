 .PHONY: serve serve-openai client

serve:
	VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 python serve/serve.py --simple --backend $${BACKEND:-vllm} --model $${MODEL:-microsoft/Phi-3-mini-4k-instruct} --host $${HOST:-0.0.0.0} --port $${PORT:-8000}

serve-openai:
	uv run python serve/serve.py --openai --backend vllm --model $$MODEL --host $$HOST --port $$PORT

client:
	uv run python serve/client.py --host $${HOST:-127.0.0.1} --port $${PORT:-8000}

stream:
	uv run python serve/streaming_client.py --host $${HOST:-127.0.0.1} --port $${PORT:-8000} --stream --prompt "$${PROMPT:-Write a story about AI}"

stream-test:
	uv run python serve/streaming_client.py --host $${HOST:-127.0.0.1} --port $${PORT:-8000} --concurrent --clients 5

perf-test:
	uv run python serve/performance_test.py --host $${HOST:-127.0.0.1} --port $${PORT:-8000}

eval-custom:
	uv run python eval_runner/simple_eval.py --server $${SERVER:-http://127.0.0.1:8000} --limit $${LIMIT:-10}

eval-all:
	uv run python eval_runner/run_eval.py --benchmark all --server $${SERVER:-http://127.0.0.1:8000} --limit $${LIMIT:-10}

eval-mmlu:
	uv run python eval_runner/run_eval.py --benchmark mmlu --server $${SERVER:-http://127.0.0.1:8000} --limit $${LIMIT:-10}

eval-hellaswag:
	uv run python eval_runner/run_eval.py --benchmark hellaswag --server $${SERVER:-http://127.0.0.1:8000} --limit $${LIMIT:-10}

# Load testing targets
load-test:
	uv run python perf/load_test.py --requests $${REQUESTS:-100} --concurrency $${CONCURRENCY:-10}

load-test-comprehensive:
	uv run python perf/load_test.py --comprehensive

load-test-short:
	uv run python perf/load_test.py --prompt-type short --requests 50 --concurrency 5

load-test-long:
	uv run python perf/load_test.py --prompt-type long --requests 30 --concurrency 3

load-test-no-cache:
	uv run python perf/load_test.py --no-caching --requests 50

load-test-with-stop:
	uv run python perf/load_test.py --stop-sequence "\n\n" --requests 30

# Guardrails testing
guardrails:
	uv run python guardrails/validate.py

guardrails-report:
	uv run python guardrails/validate.py --output guardrails/detailed_report.md

# HellaSwag optimization
improve-data:
	uv run python improve/prepare_data.py --test-size 100 --few-shot-examples 5

improve-optimize:
	uv run python improve/optimize_prompt.py --server $${SERVER:-http://127.0.0.1:8000}

improve-infer:
	uv run python improve/infer.py --server $${SERVER:-http://127.0.0.1:8000} --method self_consistency

improve-all:
	cd improve && ./eval.sh


