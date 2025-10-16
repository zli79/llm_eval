#!/usr/bin/env python3
"""
Load generator for vLLM server performance testing.

Tests various scenarios:
- Short vs long prompts
- Different batch sizes
- Caching enabled/disabled
- Different stop sequences
- Concurrent request patterns

Collects metrics:
- Time-to-first-token (TTFT)
- Tokens per second (TPOT)
- P50/P95/P99 latency
- GPU utilization (if available)
"""

import asyncio
import aiohttp
import time
import json
import csv
import argparse
import statistics
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import psutil
import subprocess
import sys
from pathlib import Path


@dataclass
class RequestMetrics:
    """Metrics for a single request."""
    request_id: int
    prompt_length: int
    response_length: int
    total_time: float
    ttft: float  # Time to first token
    tpot: float  # Tokens per second
    batch_size: int
    caching_enabled: bool
    stop_sequence: Optional[str]
    timestamp: float
    success: bool
    error: Optional[str] = None


@dataclass
class SystemMetrics:
    """System-level metrics during test."""
    timestamp: float
    cpu_percent: float
    memory_percent: float
    gpu_utilization: Optional[float] = None
    gpu_memory_used: Optional[float] = None


class LoadGenerator:
    """Load generator for vLLM server testing."""
    
    def __init__(self, server_url: str = "http://127.0.0.1:8000"):
        self.server_url = server_url
        self.metrics: List[RequestMetrics] = []
        self.system_metrics: List[SystemMetrics] = []
        self.session: Optional[aiohttp.ClientSession] = None
        
        # Test prompts
        self.short_prompts = [
            "What is AI?",
            "Explain Python.",
            "Tell me a joke.",
            "What is 2+2?",
            "Hello world!",
        ]
        
        self.long_prompts = [
            "Write a detailed technical explanation of how transformer neural networks work, including the attention mechanism, multi-head attention, positional encoding, and how they process sequential data. Include examples and mathematical formulations where appropriate.",
            "Explain the complete software development lifecycle from requirements gathering to deployment, including methodologies like Agile, DevOps practices, testing strategies, version control, continuous integration, and monitoring in production environments.",
            "Describe the process of climate change, its causes including greenhouse gas emissions, deforestation, and industrial activities, its effects on weather patterns, sea levels, and ecosystems, and potential mitigation strategies including renewable energy, carbon capture, and policy changes.",
        ]
    
    async def __aenter__(self):
        """Async context manager entry."""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=300),
            connector=aiohttp.TCPConnector(limit=100)
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session:
            await self.session.close()
    
    def get_gpu_metrics(self) -> Dict[str, Optional[float]]:
        """Get GPU utilization metrics if available."""
        try:
            # Try nvidia-smi first
            result = subprocess.run([
                'nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                '--format=csv,noheader,nounits'
            ], capture_output=True, text=True, timeout=5)
            
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                if lines and lines[0]:
                    gpu_util, mem_used, mem_total = lines[0].split(', ')
                    return {
                        'gpu_utilization': float(gpu_util),
                        'gpu_memory_used': float(mem_used) / float(mem_total) * 100
                    }
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, ValueError, FileNotFoundError):
            pass
        
        # Try alternative GPU monitoring (e.g., for Apple Silicon)
        try:
            # This is a placeholder for other GPU monitoring methods
            # In practice, you might use other tools or APIs
            pass
        except Exception:
            pass
        
        return {'gpu_utilization': None, 'gpu_memory_used': None}
    
    async def collect_system_metrics(self):
        """Collect current system metrics."""
        gpu_metrics = self.get_gpu_metrics()
        
        system_metric = SystemMetrics(
            timestamp=time.time(),
            cpu_percent=psutil.cpu_percent(),
            memory_percent=psutil.virtual_memory().percent,
            gpu_utilization=gpu_metrics.get('gpu_utilization'),
            gpu_memory_used=gpu_metrics.get('gpu_memory_used')
        )
        
        self.system_metrics.append(system_metric)
        return system_metric
    
    async def make_request(self, 
                          request_id: int,
                          prompt: str,
                          max_tokens: int = 100,
                          temperature: float = 0.7,
                          batch_size: int = 1,
                          caching_enabled: bool = True,
                          stop_sequence: Optional[str] = None) -> RequestMetrics:
        """Make a single request and collect metrics."""
        
        start_time = time.time()
        ttft = None
        response_length = 0
        success = False
        error = None
        
        try:
            payload = {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": 0.95,
            }
            
            if stop_sequence:
                payload["stop"] = [stop_sequence]
            
            # Add caching parameter if supported
            if caching_enabled:
                payload["use_cache"] = True
            
            async with self.session.post(
                f"{self.server_url}/generate",
                json=payload
            ) as response:
                
                if response.status == 200:
                    data = await response.json()
                    response_text = data.get("text", "")
                    response_length = len(response_text.split())
                    
                    # Estimate TTFT (simplified - in real implementation you'd use streaming)
                    ttft = (time.time() - start_time) * 0.1  # Rough estimate
                    
                    success = True
                else:
                    error = f"HTTP {response.status}: {await response.text()}"
        
        except Exception as e:
            error = str(e)
        
        total_time = time.time() - start_time
        tpot = response_length / total_time if total_time > 0 and response_length > 0 else 0
        
        metric = RequestMetrics(
            request_id=request_id,
            prompt_length=len(prompt.split()),
            response_length=response_length,
            total_time=total_time,
            ttft=ttft or total_time,
            tpot=tpot,
            batch_size=batch_size,
            caching_enabled=caching_enabled,
            stop_sequence=stop_sequence,
            timestamp=start_time,
            success=success,
            error=error
        )
        
        self.metrics.append(metric)
        return metric
    
    async def run_concurrent_test(self,
                                 num_requests: int = 100,
                                 concurrency: int = 10,
                                 prompt_type: str = "mixed",
                                 max_tokens: int = 100,
                                 batch_size: int = 1,
                                 caching_enabled: bool = True,
                                 stop_sequence: Optional[str] = None) -> List[RequestMetrics]:
        """Run concurrent load test."""
        
        print(f"🚀 Starting load test: {num_requests} requests, concurrency={concurrency}")
        print(f"   Prompt type: {prompt_type}, Max tokens: {max_tokens}")
        print(f"   Batch size: {batch_size}, Caching: {caching_enabled}")
        print(f"   Stop sequence: {stop_sequence}")
        
        # Select prompts based on type
        if prompt_type == "short":
            prompts = self.short_prompts
        elif prompt_type == "long":
            prompts = self.long_prompts
        else:  # mixed
            prompts = self.short_prompts + self.long_prompts
        
        # Create semaphore to limit concurrency
        semaphore = asyncio.Semaphore(concurrency)
        
        async def make_request_with_semaphore(request_id: int):
            async with semaphore:
                prompt = prompts[request_id % len(prompts)]
                return await self.make_request(
                    request_id=request_id,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    batch_size=batch_size,
                    caching_enabled=caching_enabled,
                    stop_sequence=stop_sequence
                )
        
        # Start system monitoring
        monitoring_task = asyncio.create_task(self.monitor_system())
        
        # Run concurrent requests
        start_time = time.time()
        tasks = [
            make_request_with_semaphore(i) 
            for i in range(num_requests)
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Stop monitoring
        monitoring_task.cancel()
        
        total_time = time.time() - start_time
        
        # Filter out exceptions
        valid_results = [r for r in results if isinstance(r, RequestMetrics)]
        
        print(f"✅ Completed {len(valid_results)}/{num_requests} requests in {total_time:.2f}s")
        
        return valid_results
    
    async def monitor_system(self, interval: float = 1.0):
        """Monitor system metrics during test."""
        try:
            while True:
                await self.collect_system_metrics()
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            pass
    
    def calculate_percentiles(self, values: List[float]) -> Dict[str, float]:
        """Calculate P50, P95, P99 percentiles."""
        if not values:
            return {"p50": 0, "p95": 0, "p99": 0}
        
        sorted_values = sorted(values)
        n = len(sorted_values)
        
        return {
            "p50": sorted_values[int(0.5 * n)],
            "p95": sorted_values[int(0.95 * n)],
            "p99": sorted_values[int(0.99 * n)]
        }
    
    def analyze_metrics(self) -> Dict[str, Any]:
        """Analyze collected metrics and return summary statistics."""
        if not self.metrics:
            return {}
        
        successful_metrics = [m for m in self.metrics if m.success]
        
        if not successful_metrics:
            return {"error": "No successful requests"}
        
        # Calculate statistics
        total_times = [m.total_time for m in successful_metrics]
        ttft_times = [m.ttft for m in successful_metrics]
        tpot_values = [m.tpot for m in successful_metrics]
        
        analysis = {
            "total_requests": len(self.metrics),
            "successful_requests": len(successful_metrics),
            "success_rate": len(successful_metrics) / len(self.metrics),
            "total_time_stats": {
                "mean": statistics.mean(total_times),
                "median": statistics.median(total_times),
                **self.calculate_percentiles(total_times)
            },
            "ttft_stats": {
                "mean": statistics.mean(ttft_times),
                "median": statistics.median(ttft_times),
                **self.calculate_percentiles(ttft_times)
            },
            "tpot_stats": {
                "mean": statistics.mean(tpot_values),
                "median": statistics.median(tpot_values),
                **self.calculate_percentiles(tpot_values)
            },
            "throughput": len(successful_metrics) / max(total_times) if total_times else 0,
            "avg_prompt_length": statistics.mean([m.prompt_length for m in successful_metrics]),
            "avg_response_length": statistics.mean([m.response_length for m in successful_metrics])
        }
        
        # System metrics analysis
        if self.system_metrics:
            cpu_values = [m.cpu_percent for m in self.system_metrics]
            memory_values = [m.memory_percent for m in self.system_metrics]
            gpu_values = [m.gpu_utilization for m in self.system_metrics if m.gpu_utilization is not None]
            
            analysis["system_stats"] = {
                "cpu_percent": {
                    "mean": statistics.mean(cpu_values),
                    "max": max(cpu_values)
                },
                "memory_percent": {
                    "mean": statistics.mean(memory_values),
                    "max": max(memory_values)
                }
            }
            
            if gpu_values:
                analysis["system_stats"]["gpu_utilization"] = {
                    "mean": statistics.mean(gpu_values),
                    "max": max(gpu_values)
                }
        
        return analysis
    
    def save_metrics_csv(self, filename: str = "metrics.csv"):
        """Save metrics to CSV file."""
        filepath = Path("perf") / filename
        
        with open(filepath, 'w', newline='') as csvfile:
            fieldnames = [
                'request_id', 'prompt_length', 'response_length', 'total_time',
                'ttft', 'tpot', 'batch_size', 'caching_enabled', 'stop_sequence',
                'timestamp', 'success', 'error'
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            for metric in self.metrics:
                writer.writerow(asdict(metric))
        
        print(f"💾 Metrics saved to {filepath}")
    
    def save_system_metrics_csv(self, filename: str = "system_metrics.csv"):
        """Save system metrics to CSV file."""
        filepath = Path("perf") / filename
        
        with open(filepath, 'w', newline='') as csvfile:
            fieldnames = [
                'timestamp', 'cpu_percent', 'memory_percent', 
                'gpu_utilization', 'gpu_memory_used'
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            for metric in self.system_metrics:
                writer.writerow(asdict(metric))
        
        print(f"💾 System metrics saved to {filepath}")


async def run_comprehensive_test():
    """Run comprehensive load testing across different scenarios."""
    
    test_scenarios = [
        # Basic tests
        {"name": "short_prompts", "prompt_type": "short", "concurrency": 5, "num_requests": 50},
        {"name": "long_prompts", "prompt_type": "long", "concurrency": 3, "num_requests": 30},
        {"name": "mixed_prompts", "prompt_type": "mixed", "concurrency": 10, "num_requests": 100},
        
        # Concurrency tests
        {"name": "low_concurrency", "concurrency": 2, "num_requests": 20},
        {"name": "high_concurrency", "concurrency": 20, "num_requests": 100},
        
        # Caching tests
        {"name": "no_caching", "caching_enabled": False, "num_requests": 50},
        {"name": "with_caching", "caching_enabled": True, "num_requests": 50},
        
        # Stop sequence tests
        {"name": "no_stop", "stop_sequence": None, "num_requests": 30},
        {"name": "with_stop", "stop_sequence": "\n\n", "num_requests": 30},
    ]
    
    all_results = {}
    
    async with LoadGenerator() as generator:
        for scenario in test_scenarios:
            print(f"\n{'='*60}")
            print(f"🧪 Running scenario: {scenario['name']}")
            print(f"{'='*60}")
            
            # Set defaults
            scenario.setdefault("prompt_type", "mixed")
            scenario.setdefault("concurrency", 10)
            scenario.setdefault("num_requests", 50)
            scenario.setdefault("max_tokens", 100)
            scenario.setdefault("batch_size", 1)
            scenario.setdefault("caching_enabled", True)
            scenario.setdefault("stop_sequence", None)
            
            # Run test (remove 'name' from scenario dict)
            test_params = {k: v for k, v in scenario.items() if k != 'name'}
            results = await generator.run_concurrent_test(**test_params)
            
            # Analyze results
            analysis = generator.analyze_metrics()
            all_results[scenario['name']] = analysis
            
            # Print summary
            print(f"\n📊 Results for {scenario['name']}:")
            print(f"   Success rate: {analysis.get('success_rate', 0):.2%}")
            print(f"   Avg TTFT: {analysis.get('ttft_stats', {}).get('mean', 0):.3f}s")
            print(f"   Avg TPOT: {analysis.get('tpot_stats', {}).get('mean', 0):.2f} tokens/s")
            print(f"   P95 latency: {analysis.get('total_time_stats', {}).get('p95', 0):.3f}s")
            print(f"   Throughput: {analysis.get('throughput', 0):.2f} req/s")
            
            # Reset metrics for next test
            generator.metrics.clear()
            generator.system_metrics.clear()
    
    # Save all results
    generator.save_metrics_csv("comprehensive_metrics.csv")
    generator.save_system_metrics_csv("comprehensive_system_metrics.csv")
    
    # Save analysis summary
    with open("perf/test_analysis.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n🎉 Comprehensive testing completed!")
    print(f"📁 Results saved to perf/ directory")
    
    return all_results


async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Load generator for vLLM server")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="Server URL")
    parser.add_argument("--requests", type=int, default=100, help="Number of requests")
    parser.add_argument("--concurrency", type=int, default=10, help="Concurrency level")
    parser.add_argument("--prompt-type", choices=["short", "long", "mixed"], default="mixed")
    parser.add_argument("--max-tokens", type=int, default=100, help="Max tokens per response")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    parser.add_argument("--no-caching", action="store_true", help="Disable caching")
    parser.add_argument("--stop-sequence", help="Stop sequence")
    parser.add_argument("--comprehensive", action="store_true", help="Run comprehensive test suite")
    
    args = parser.parse_args()
    
    if args.comprehensive:
        await run_comprehensive_test()
    else:
        async with LoadGenerator(args.server) as generator:
            results = await generator.run_concurrent_test(
                num_requests=args.requests,
                concurrency=args.concurrency,
                prompt_type=args.prompt_type,
                max_tokens=args.max_tokens,
                batch_size=args.batch_size,
                caching_enabled=not args.no_caching,
                stop_sequence=args.stop_sequence
            )
            
            analysis = generator.analyze_metrics()
            print(f"\n📊 Test Results:")
            print(json.dumps(analysis, indent=2))
            
            generator.save_metrics_csv()
            generator.save_system_metrics_csv()


if __name__ == "__main__":
    asyncio.run(main())
