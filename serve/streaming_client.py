#!/usr/bin/env python3
"""
Streaming client for LLM evaluation server with configurable parameters
and concurrent testing capabilities.
"""

import argparse
import asyncio
import json
import time
from typing import Dict, List, Optional, AsyncGenerator
import aiohttp
import statistics
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import threading


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.95
    stop: Optional[List[str]] = None


@dataclass
class PerformanceMetrics:
    """Performance metrics for a single request."""
    request_id: str
    start_time: float
    end_time: float
    first_token_time: float
    total_tokens: int
    tokens_per_second: float
    success: bool
    error: Optional[str] = None


class StreamingClient:
    """Client for streaming text generation with performance monitoring."""
    
    def __init__(self, host: str = "127.0.0.1", port: int = 8000):
        self.base_url = f"http://{host}:{port}"
        self.session: Optional[aiohttp.ClientSession] = None
        
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def generate_stream(
        self, 
        prompt: str, 
        config: GenerationConfig,
        request_id: str = None
    ) -> AsyncGenerator[Dict, None]:
        """Stream text generation with real-time token delivery."""
        if not self.session:
            raise RuntimeError("Client not initialized. Use async context manager.")
            
        if not request_id:
            request_id = f"req_{int(time.time() * 1000)}"
            
        payload = {
            "prompt": prompt,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
        }
        if config.stop:
            payload["stop"] = config.stop
            
        try:
            async with self.session.post(
                f"{self.base_url}/generate/stream",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=300)
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    yield {
                        "request_id": request_id,
                        "error": f"HTTP {response.status}: {error_text}",
                        "finished": True
                    }
                    return
                    
                async for line in response.content:
                    line = line.decode('utf-8').strip()
                    if line.startswith('data: '):
                        try:
                            data = json.loads(line[6:])  # Remove 'data: ' prefix
                            data["request_id"] = request_id
                            yield data
                        except json.JSONDecodeError:
                            continue
                            
        except asyncio.TimeoutError:
            yield {
                "request_id": request_id,
                "error": "Request timeout",
                "finished": True
            }
        except Exception as e:
            yield {
                "request_id": request_id,
                "error": str(e),
                "finished": True
            }
    
    async def generate_complete(
        self, 
        prompt: str, 
        config: GenerationConfig,
        request_id: str = None
    ) -> Dict:
        """Generate complete text and return full response."""
        if not request_id:
            request_id = f"req_{int(time.time() * 1000)}"
            
        start_time = time.time()
        first_token_time = None
        full_text = ""
        total_tokens = 0
        
        try:
            async for chunk in self.generate_stream(prompt, config, request_id):
                if "error" in chunk:
                    return {
                        "request_id": request_id,
                        "success": False,
                        "error": chunk["error"],
                        "text": "",
                        "metrics": PerformanceMetrics(
                            request_id=request_id,
                            start_time=start_time,
                            end_time=time.time(),
                            first_token_time=first_token_time or time.time(),
                            total_tokens=total_tokens,
                            tokens_per_second=0.0,
                            success=False,
                            error=chunk["error"]
                        )
                    }
                
                if chunk.get("token"):
                    if first_token_time is None:
                        first_token_time = time.time()
                    full_text += chunk["token"]
                    total_tokens += 1
                
                if chunk.get("finished"):
                    end_time = time.time()
                    duration = end_time - start_time
                    tokens_per_second = total_tokens / duration if duration > 0 else 0.0
                    
                    return {
                        "request_id": request_id,
                        "success": True,
                        "text": full_text,
                        "metrics": PerformanceMetrics(
                            request_id=request_id,
                            start_time=start_time,
                            end_time=end_time,
                            first_token_time=first_token_time or end_time,
                            total_tokens=total_tokens,
                            tokens_per_second=tokens_per_second,
                            success=True
                        )
                    }
                    
        except Exception as e:
            return {
                "request_id": request_id,
                "success": False,
                "error": str(e),
                "text": "",
                "metrics": PerformanceMetrics(
                    request_id=request_id,
                    start_time=start_time,
                    end_time=time.time(),
                    first_token_time=first_token_time or time.time(),
                    total_tokens=total_tokens,
                    tokens_per_second=0.0,
                    success=False,
                    error=str(e)
                )
            }


class ConcurrentTester:
    """Test concurrent client performance and validate no degradation."""
    
    def __init__(self, host: str = "127.0.0.1", port: int = 8000):
        self.host = host
        self.port = port
        
    async def run_concurrent_test(
        self,
        prompts: List[str],
        config: GenerationConfig,
        num_clients: int = 5,
        delay_between_requests: float = 0.1
    ) -> Dict:
        """Run concurrent clients and measure performance."""
        print(f"🚀 Starting concurrent test with {num_clients} clients...")
        
        # Create client tasks
        tasks = []
        for i in range(num_clients):
            prompt = prompts[i % len(prompts)]
            request_id = f"concurrent_{i}_{int(time.time() * 1000)}"
            task = self._run_single_request(prompt, config, request_id, i * delay_between_requests)
            tasks.append(task)
        
        # Run all tasks concurrently
        start_time = time.time()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        total_time = time.time() - start_time
        
        # Process results
        successful_results = []
        failed_results = []
        
        for result in results:
            if isinstance(result, Exception):
                failed_results.append({"error": str(result)})
            elif result.get("success"):
                successful_results.append(result)
            else:
                failed_results.append(result)
        
        # Calculate metrics
        metrics = self._calculate_metrics(successful_results, total_time)
        
        return {
            "total_requests": num_clients,
            "successful_requests": len(successful_results),
            "failed_requests": len(failed_results),
            "total_time": total_time,
            "metrics": metrics,
            "results": successful_results,
            "failures": failed_results
        }
    
    async def _run_single_request(
        self, 
        prompt: str, 
        config: GenerationConfig, 
        request_id: str,
        delay: float
    ) -> Dict:
        """Run a single request with optional delay."""
        if delay > 0:
            await asyncio.sleep(delay)
            
        async with StreamingClient(self.host, self.port) as client:
            return await client.generate_complete(prompt, config, request_id)
    
    def _calculate_metrics(self, results: List[Dict], total_time: float) -> Dict:
        """Calculate performance metrics from results."""
        if not results:
            return {"error": "No successful results to analyze"}
        
        metrics_list = [r["metrics"] for r in results]
        
        # Calculate statistics
        tokens_per_second = [m.tokens_per_second for m in metrics_list]
        first_token_times = [m.first_token_time - m.start_time for m in metrics_list]
        total_tokens = [m.total_tokens for m in metrics_list]
        
        return {
            "avg_tokens_per_second": statistics.mean(tokens_per_second),
            "median_tokens_per_second": statistics.median(tokens_per_second),
            "min_tokens_per_second": min(tokens_per_second),
            "max_tokens_per_second": max(tokens_per_second),
            "avg_first_token_time": statistics.mean(first_token_times),
            "median_first_token_time": statistics.median(first_token_times),
            "avg_total_tokens": statistics.mean(total_tokens),
            "total_tokens_generated": sum(total_tokens),
            "requests_per_second": len(results) / total_time if total_time > 0 else 0,
            "throughput_tokens_per_second": sum(total_tokens) / total_time if total_time > 0 else 0
        }


async def demo_streaming(prompt: str, config: GenerationConfig):
    """Demonstrate streaming functionality."""
    print("🎬 Streaming Demo")
    print("=" * 50)
    
    async with StreamingClient() as client:
        print("Streaming response:")
        print("-" * 30)
        
        async for chunk in client.generate_stream(prompt, config):
            if chunk.get("token"):
                print(chunk["token"], end="", flush=True)
            elif chunk.get("finished"):
                print(f"\n\n✅ Generation complete!")
                break
            elif chunk.get("error"):
                print(f"\n❌ Error: {chunk['error']}")
                break


async def demo_concurrent_test():
    """Demonstrate concurrent testing."""
    print("\n🧪 Concurrent Performance Test")
    print("=" * 50)
    
    config = GenerationConfig(
        max_tokens=32,
        temperature=0.8,
        top_p=0.9
    )
    
    prompts = [
        "Explain quantum computing in one sentence.",
        "What is machine learning?",
        "Describe the future of AI.",
        "How does neural networks work?",
        "What is deep learning?"
    ]
    
    tester = ConcurrentTester()
    results = await tester.run_concurrent_test(
        prompts=prompts,
        config=config,
        num_clients=5,
        delay_between_requests=0.2
    )
    
    print(f"📊 Results:")
    print(f"   Total requests: {results['total_requests']}")
    print(f"   Successful: {results['successful_requests']}")
    print(f"   Failed: {results['failed_requests']}")
    print(f"   Total time: {results['total_time']:.2f}s")
    
    if results['metrics'] and 'error' not in results['metrics']:
        m = results['metrics']
        print(f"   Avg tokens/sec: {m['avg_tokens_per_second']:.2f}")
        print(f"   Avg first token: {m['avg_first_token_time']:.2f}s")
        print(f"   Requests/sec: {m['requests_per_second']:.2f}")
        print(f"   Throughput: {m['throughput_tokens_per_second']:.2f} tokens/sec")
    
    if results['failures']:
        print(f"\n❌ Failures:")
        for failure in results['failures']:
            print(f"   {failure}")


def main():
    parser = argparse.ArgumentParser(description="Streaming LLM Client")
    parser.add_argument("--host", default="127.0.0.1", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--prompt", default="Write a haiku about technology.", help="Prompt to generate")
    parser.add_argument("--max-tokens", type=int, default=128, help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling")
    parser.add_argument("--stop", nargs="*", help="Stop sequences")
    parser.add_argument("--stream", action="store_true", help="Use streaming mode")
    parser.add_argument("--concurrent", action="store_true", help="Run concurrent test")
    parser.add_argument("--clients", type=int, default=5, help="Number of concurrent clients")
    
    args = parser.parse_args()
    
    config = GenerationConfig(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stop=args.stop
    )
    
    async def run():
        if args.concurrent:
            await demo_concurrent_test()
        elif args.stream:
            await demo_streaming(args.prompt, config)
        else:
            # Single request mode
            async with StreamingClient(args.host, args.port) as client:
                result = await client.generate_complete(args.prompt, config)
                
                if result["success"]:
                    print(f"✅ Generated text:")
                    print(f"{result['text']}")
                    print(f"\n📊 Metrics:")
                    m = result["metrics"]
                    print(f"   Tokens: {m.total_tokens}")
                    print(f"   Speed: {m.tokens_per_second:.2f} tokens/sec")
                    print(f"   First token: {m.first_token_time - m.start_time:.2f}s")
                else:
                    print(f"❌ Error: {result['error']}")
    
    asyncio.run(run())


if __name__ == "__main__":
    main()
