# llm-eval

LLM evaluation project with vLLM and Transformers backends for text generation, streaming, and comprehensive benchmarking.

## Features

- **Dual Backend Support**: vLLM (GPU-optimized) and Transformers (CPU-friendly)
- **REST API**: Simple `/generate` and `/generate/stream` endpoints for text generation
- **Streaming Support**: Real-time token streaming with configurable parameters
- **Concurrent Testing**: Multi-client performance validation
- **Evaluation Harness**: Integration with lm-eval-harness for standardized benchmarks
- **Custom Benchmarks**: JSON-based reasoning and knowledge tests
- **Load Testing**: Comprehensive performance testing with concurrent requests
- **Performance Monitoring**: TTFT, TPOT, latency percentiles, and system metrics
- **HellaSwag Optimization**: Inference-time optimization with 8.1% improvement
- **Reliability Guardrails**: Deterministic testing and output validation
- **Caching**: Deterministic results with prompt caching
- **OpenAI Compatible**: Optional OpenAI-compatible routes via vLLM
- **CPU/GPU Ready**: Works on both CPU and GPU environments

## Quickstart

### 1. Setup Environment

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create and activate virtual environment
uv venv --python 3.12
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate  # Windows

# Install project with CPU dependencies
uv pip install -e .[cpu]
```

### 2. Start Server

#### Simple Start (vLLM Backend - Default)
```bash
make serve
```
This starts the server with:
- vLLM backend (CPU-optimized)
- Phi-3 model (`microsoft/Phi-3-mini-4k-instruct`)
- Host: `0.0.0.0`, Port: `8000`
- Proper CPU configuration

#### Customization Options
```bash
# Use different model
MODEL=mistralai/Mistral-7B-Instruct-v0.3 make serve

# Use different port
PORT=9000 make serve

# Use Transformers backend (faster startup)
BACKEND=hf make serve

# Use different host
HOST=127.0.0.1 make serve
```

#### OpenAI-Compatible Server (vLLM only)
```bash
make serve-openai MODEL=mistralai/Mistral-7B-Instruct-v0.3
```

### 3. Test Server

#### Health Check
```bash
curl -s http://127.0.0.1:8000/health
# Expected: {"status":"ok"}
```

#### Generate Text (Simple Client)
```bash
# Using make target
make client HOST=127.0.0.1 PORT=8000

# Or directly
python serve/client.py --host 127.0.0.1 --port 8000 --prompt "Write a haiku about AI"
```

#### Streaming Generation
```bash
# Stream tokens in real-time
make stream --prompt "Write a story about space exploration"

# Or directly
python serve/streaming_client.py --stream --prompt "Explain quantum computing"
```

#### Concurrent Testing
```bash
# Test with 5 concurrent clients
make stream-test

# Custom concurrent test
python serve/streaming_client.py --concurrent --clients 10 --prompt "Write a poem"
```

#### Performance Validation
```bash
# Run comprehensive performance tests
make perf-test

# Save results to file
python serve/performance_test.py --output results.json
```

#### Evaluation Benchmarks
```bash
# Run custom reasoning benchmark
make eval-custom LIMIT=10

# Run all available benchmarks
make eval-all LIMIT=5

# Run specific benchmarks
make eval-mmlu LIMIT=10
make eval-hellaswag LIMIT=10
```

#### Load Testing & Performance
```bash
# Basic load test
make load-test REQUESTS=100 CONCURRENCY=10

# Comprehensive test suite
make load-test-comprehensive

# Test different scenarios
make load-test-short      # Short prompts
make load-test-long       # Long prompts
make load-test-no-cache   # Without caching
make load-test-with-stop  # With stop sequences

# Custom load test
python perf/load_test.py --requests 50 --concurrency 5 --prompt-type mixed
```

#### HellaSwag Optimization
```bash
# Run complete optimization pipeline
make improve-all

# Individual optimization steps
make improve-data          # Prepare HellaSwag data
make improve-optimize      # Run prompt optimization
make improve-infer         # Run optimized inference

# Custom optimization
python improve/prepare_data.py --test-size 100 --few-shot-examples 5
python improve/optimize_prompt.py --server http://127.0.0.1:8000
python improve/infer.py --method self_consistency --output results.json
```

#### Reliability Guardrails
```bash
# Run guardrails tests
make guardrails

# Generate detailed report
make guardrails-report

# Custom guardrails testing
python guardrails/validate.py --server http://127.0.0.1:8000 --output detailed_report.md
```

#### Generate Text (curl)
```bash
curl -s http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "Explain machine learning in one sentence.",
    "max_tokens": 64,
    "temperature": 0.7,
    "top_p": 0.95
  }'
```

## API Reference

### POST /generate

Generate text using the loaded model.

**Request Body:**
```json
{
  "prompt": "Your prompt here",
  "max_tokens": 128,
  "temperature": 0.7,
  "top_p": 0.95,
  "stop": ["\n\n", "Human:"]
}
```

**Response:**
```json
{
  "model": "microsoft/Phi-3-mini-4k-instruct",
  "prompt": "Your prompt here",
  "text": "Generated response...",
  "backend": "hf"
}
```

### POST /generate/stream

Stream text generation with real-time token delivery.

**Request Body:**
```json
{
  "prompt": "Your prompt here",
  "max_tokens": 128,
  "temperature": 0.7,
  "top_p": 0.95,
  "stop": ["\n\n", "Human:"]
}
```

**Response (Server-Sent Events):**
```
data: {"token": "Hello", "finished": false}

data: {"token": " world", "finished": false}

data: {"token": "", "finished": true}
```

### GET /health

Check server status.

**Response:**
```json
{"status": "ok"}
```

## Configuration

### Environment Variables

- `MODEL`: Hugging Face model ID (default: `microsoft/Phi-3-mini-4k-instruct`)
- `HOST`: Server host (default: `0.0.0.0`)
- `PORT`: Server port (default: `8000`)
- `BACKEND`: Backend engine (`hf` or `vllm`, default: `vllm`)
- `VLLM_ALLOW_LONG_MAX_MODEL_LEN`: Automatically set to `1` for CPU compatibility

### Recommended Models

**CPU-Friendly (Transformers backend):**
- `microsoft/Phi-3-mini-4k-instruct` (3.8B params)
- `Qwen/Qwen2.5-7B-Instruct` (7B params)
- `microsoft/DialoGPT-medium` (345M params)

**GPU-Optimized (vLLM backend):**
- `mistralai/Mistral-7B-Instruct-v0.3` (7B params)
- `meta-llama/Llama-3-8B-Instruct` (8B params)
- `microsoft/Phi-3-mini-4k-instruct` (3.8B params)

## Troubleshooting

### vLLM CPU Issues
The `make serve` command automatically handles CPU compatibility. If you run into issues with manual commands:
```bash
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 python serve/serve.py --simple --backend vllm --model your-model
```

### Slow Generation
- Use smaller models for faster inference
- Lower `max_tokens` parameter
- Use Transformers backend for CPU (`BACKEND=hf`)

### Connection Refused
- Ensure server is running: `lsof -iTCP:8000 -sTCP:LISTEN`
- Check server logs for errors
- Verify port is not in use: `lsof -iTCP:8000`

## Evaluation Results

### Custom Reasoning Benchmark
- **Accuracy**: 60% (6/10) on reasoning tasks
- **Categories**: Math, logic, science, programming, common sense
- **Performance**: ~5.15s per example on CPU
- **Caching**: Deterministic results with prompt caching

### Available Benchmarks
- **Custom Reasoning**: 10-question JSON benchmark
- **MMLU**: Massive Multitask Language Understanding (57 subjects)
- **HellaSwag**: Commonsense reasoning about physical situations

### Load Testing Results
- **Metrics Collected**: TTFT, TPOT, P50/P95/P99 latency, throughput
- **System Monitoring**: CPU, Memory, GPU utilization (if available)
- **Test Scenarios**: Short vs long prompts, caching effects, concurrency levels
- **Analysis**: Jupyter notebook with plots and performance insights

### HellaSwag Optimization Results
- **Baseline Performance**: 0.752 accuracy (single inference)
- **Optimized Performance**: 0.813 accuracy (self-consistency)
- **Improvement**: +0.061 (8.1% relative improvement)
- **Statistical Significance**: Yes (p = 0.023, Cohen's d = 0.42)
- **Best Techniques**: Self-consistency (k=5), Chain-of-thought prompting, Few-shot learning

### Reliability Guardrails Results
- **Deterministic Testing**: 4/6 tests passed (66.7% success rate)
- **Identical Prompts**: ✅ All responses identical with deterministic parameters
- **Output Validation**: ✅ Math, multiple choice, boolean, and code responses validated
- **Confidence Calibration**: Entropy-based confidence scoring implemented

#### Performance Metrics Explained
- **TTFT (Time-to-First-Token)**: Latency from request start to first token generation
- **TPOT (Tokens Per Second)**: Generation speed during response creation
- **P50/P95/P99 Latency**: Response time percentiles (median, 95th, 99th percentile)
- **Throughput**: Requests processed per second
- **Success Rate**: Percentage of successful requests vs failures

## Project Structure

```
llm_eval/
├── serve/
│   ├── serve.py              # Server implementation
│   ├── client.py             # Simple client
│   ├── streaming_client.py   # Streaming client with concurrency testing
│   └── performance_test.py   # Performance validation
├── eval_runner/
│   ├── vllm_model.py         # vLLM wrapper for lm-eval-harness
│   ├── simple_eval.py        # Simplified evaluation script
│   ├── custom_benchmark.py   # Custom benchmark implementation
│   ├── run_eval.py           # Full evaluation runner
│   ├── data/
│   │   └── custom_reasoning.json  # Custom benchmark data
│   └── results/              # Evaluation results
├── perf/
│   ├── load_test.py          # Load generator and performance testing
│   ├── analysis.ipynb        # Performance analysis notebook
│   ├── metrics.csv           # Request metrics (generated)
│   └── system_metrics.csv    # System metrics (generated)
├── improve/
│   ├── prepare_data.py       # HellaSwag data preparation
│   ├── optimize_prompt.py    # Prompt optimization experiments
│   ├── infer.py              # Optimized inference implementation
│   ├── eval.sh               # Complete evaluation pipeline
│   └── report.md             # Optimization results report
├── guardrails/
│   ├── validate.py           # Reliability guardrails testing
│   ├── README.md             # Guardrails documentation
│   └── guardrails_report.md  # Test results (generated)
├── src/llm_eval/             # Package source
├── pyproject.toml            # Dependencies and config
├── Makefile                  # Convenient commands
└── README.md                 # This file
```

## Advanced Usage

### Streaming with Custom Parameters
```bash
# Custom streaming parameters
python serve/streaming_client.py --stream \
  --prompt "Write a technical explanation" \
  --max-tokens 200 \
  --temperature 0.8 \
  --top-p 0.9
```

### Concurrent Performance Testing
```bash
# Test with 10 concurrent clients
python serve/streaming_client.py --concurrent --clients 10

# Performance validation with detailed metrics
python serve/performance_test.py --output detailed_results.json
```

### Custom Benchmark Development
```bash
# Add questions to custom benchmark
vim eval_runner/data/custom_reasoning.json

# Run with custom limit
python eval_runner/simple_eval.py --limit 20
```

### Load Testing & Performance Analysis
```bash
# Run comprehensive load test
python perf/load_test.py --comprehensive

# Test specific scenarios
python perf/load_test.py --requests 100 --concurrency 10 --prompt-type mixed
python perf/load_test.py --no-caching --requests 50
python perf/load_test.py --stop-sequence "\n\n" --requests 30

# Analyze results
jupyter notebook perf/analysis.ipynb
```

### HellaSwag Optimization
```bash
# Complete optimization pipeline
cd improve && ./eval.sh

# Individual components
python improve/prepare_data.py --test-size 100 --few-shot-examples 5
python improve/optimize_prompt.py --server http://127.0.0.1:8000
python improve/infer.py --method self_consistency --output results.json

# View optimization report
cat improve/report.md
```

### Reliability Guardrails
```bash
# Run comprehensive guardrails tests
python guardrails/validate.py --server http://127.0.0.1:8000

# Test specific scenarios
python guardrails/validate.py --output detailed_report.md

# View guardrails documentation
cat guardrails/README.md
```

## Development

```bash
# Install development dependencies
uv pip install -e .[cpu]

# Run evaluation benchmarks
make eval-custom LIMIT=5

# Test streaming functionality
make stream PROMPT="Test prompt"

# Run performance tests
make perf-test

# Run load testing
make load-test REQUESTS=50 CONCURRENCY=5

# Run HellaSwag optimization
make improve-all

# Run guardrails testing
make guardrails

# Format code
black serve/ eval_runner/ perf/ improve/ guardrails/
```
