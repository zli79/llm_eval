#!/usr/bin/env python3
"""
Performance testing and validation script for concurrent LLM clients.
Validates that multiple clients can query concurrently without performance degradation.
"""

import asyncio
import argparse
import time
import json
from typing import List, Dict
import statistics
from dataclasses import dataclass
from streaming_client import StreamingClient, GenerationConfig, ConcurrentTester


@dataclass
class TestScenario:
    """Test scenario configuration."""
    name: str
    num_clients: int
    delay_between_requests: float
    max_tokens: int
    temperature: float
    prompts: List[str]


class PerformanceValidator:
    """Validates concurrent performance and detects degradation."""
    
    def __init__(self, host: str = "127.0.0.1", port: int = 8000):
        self.host = host
        self.port = port
        self.tester = ConcurrentTester(host, port)
    
    async def run_baseline_test(self, config: GenerationConfig) -> Dict:
        """Run baseline test with single client."""
        print("📊 Running baseline test (single client)...")
        
        prompts = ["Write a short story about a robot."]
        results = await self.tester.run_concurrent_test(
            prompts=prompts,
            config=config,
            num_clients=1,
            delay_between_requests=0.0
        )
        
        return results
    
    async def run_concurrent_tests(self, config: GenerationConfig) -> List[Dict]:
        """Run tests with increasing concurrency levels."""
        test_scenarios = [
            TestScenario(
                name="Low Concurrency",
                num_clients=2,
                delay_between_requests=0.1,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
                prompts=[
                    "Explain quantum computing.",
                    "What is machine learning?",
                    "Describe neural networks.",
                    "How does AI work?",
                    "What is deep learning?"
                ]
            ),
            TestScenario(
                name="Medium Concurrency", 
                num_clients=5,
                delay_between_requests=0.05,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
                prompts=[
                    "Write a haiku about technology.",
                    "Explain blockchain in one sentence.",
                    "What is the future of computing?",
                    "Describe cloud computing.",
                    "How does encryption work?",
                    "What is data science?",
                    "Explain computer vision.",
                    "What is natural language processing?"
                ]
            ),
            TestScenario(
                name="High Concurrency",
                num_clients=10,
                delay_between_requests=0.02,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
                prompts=[
                    "Write a short poem about AI.",
                    "Explain machine learning algorithms.",
                    "What is the difference between AI and ML?",
                    "Describe supervised learning.",
                    "How does unsupervised learning work?",
                    "What is reinforcement learning?",
                    "Explain deep learning networks.",
                    "What is computer vision?",
                    "How does NLP work?",
                    "What is the future of robotics?",
                    "Describe autonomous systems.",
                    "What is edge computing?",
                    "How does IoT work?",
                    "What is 5G technology?",
                    "Explain quantum computing."
                ]
            )
        ]
        
        results = []
        for scenario in test_scenarios:
            print(f"\n🧪 Running {scenario.name} test ({scenario.num_clients} clients)...")
            
            scenario_config = GenerationConfig(
                max_tokens=scenario.max_tokens,
                temperature=scenario.temperature,
                top_p=0.95
            )
            
            result = await self.tester.run_concurrent_test(
                prompts=scenario.prompts,
                config=scenario_config,
                num_clients=scenario.num_clients,
                delay_between_requests=scenario.delay_between_requests
            )
            
            result['scenario'] = scenario.name
            results.append(result)
            
            # Brief pause between tests
            await asyncio.sleep(2)
        
        return results
    
    def analyze_performance_degradation(self, baseline: Dict, concurrent_results: List[Dict]) -> Dict:
        """Analyze if there's performance degradation with concurrency."""
        if not baseline['metrics'] or 'error' in baseline['metrics']:
            return {"error": "Baseline test failed"}
        
        baseline_metrics = baseline['metrics']
        analysis = {
            "baseline": {
                "tokens_per_second": baseline_metrics['avg_tokens_per_second'],
                "first_token_time": baseline_metrics['avg_first_token_time'],
                "requests_per_second": baseline_metrics['requests_per_second']
            },
            "concurrent_tests": [],
            "degradation_detected": False,
            "summary": {}
        }
        
        for result in concurrent_results:
            if not result['metrics'] or 'error' in result['metrics']:
                continue
                
            metrics = result['metrics']
            scenario = result.get('scenario', 'Unknown')
            
            # Calculate degradation percentages
            tps_degradation = 0
            ftt_degradation = 0
            rps_degradation = 0
            
            if baseline_metrics['avg_tokens_per_second'] > 0:
                tps_degradation = ((baseline_metrics['avg_tokens_per_second'] - metrics['avg_tokens_per_second']) 
                                 / baseline_metrics['avg_tokens_per_second']) * 100
            
            if baseline_metrics['avg_first_token_time'] > 0:
                ftt_degradation = ((metrics['avg_first_token_time'] - baseline_metrics['avg_first_token_time'])
                                 / baseline_metrics['avg_first_token_time']) * 100
            
            if baseline_metrics['requests_per_second'] > 0:
                rps_degradation = ((metrics['requests_per_second'] - baseline_metrics['requests_per_second'])
                                 / baseline_metrics['requests_per_second']) * 100
            
            test_analysis = {
                "scenario": scenario,
                "clients": result['total_requests'],
                "success_rate": result['successful_requests'] / result['total_requests'] * 100,
                "tokens_per_second": metrics['avg_tokens_per_second'],
                "first_token_time": metrics['avg_first_token_time'],
                "requests_per_second": metrics['requests_per_second'],
                "degradation": {
                    "tokens_per_second": tps_degradation,
                    "first_token_time": ftt_degradation,
                    "requests_per_second": rps_degradation
                }
            }
            
            analysis["concurrent_tests"].append(test_analysis)
            
            # Check for significant degradation (>20%)
            if (abs(tps_degradation) > 20 or abs(ftt_degradation) > 20 or 
                result['successful_requests'] / result['total_requests'] < 0.8):
                analysis["degradation_detected"] = True
        
        # Generate summary
        if analysis["concurrent_tests"]:
            avg_tps_degradation = statistics.mean([t['degradation']['tokens_per_second'] for t in analysis["concurrent_tests"]])
            avg_ftt_degradation = statistics.mean([t['degradation']['first_token_time'] for t in analysis["concurrent_tests"]])
            avg_success_rate = statistics.mean([t['success_rate'] for t in analysis["concurrent_tests"]])
            
            analysis["summary"] = {
                "avg_tokens_per_second_degradation": avg_tps_degradation,
                "avg_first_token_time_degradation": avg_ftt_degradation,
                "avg_success_rate": avg_success_rate,
                "performance_acceptable": not analysis["degradation_detected"] and avg_success_rate > 90
            }
        
        return analysis
    
    def print_analysis_report(self, analysis: Dict):
        """Print a detailed analysis report."""
        print("\n" + "="*60)
        print("📈 PERFORMANCE ANALYSIS REPORT")
        print("="*60)
        
        if "error" in analysis:
            print(f"❌ Analysis failed: {analysis['error']}")
            return
        
        baseline = analysis["baseline"]
        print(f"\n📊 Baseline Performance (Single Client):")
        print(f"   Tokens/sec: {baseline['tokens_per_second']:.2f}")
        print(f"   First token time: {baseline['first_token_time']:.2f}s")
        print(f"   Requests/sec: {baseline['requests_per_second']:.2f}")
        
        print(f"\n🧪 Concurrent Test Results:")
        for test in analysis["concurrent_tests"]:
            print(f"\n   {test['scenario']} ({test['clients']} clients):")
            print(f"   ├─ Success rate: {test['success_rate']:.1f}%")
            print(f"   ├─ Tokens/sec: {test['tokens_per_second']:.2f} ({test['degradation']['tokens_per_second']:+.1f}%)")
            print(f"   ├─ First token: {test['first_token_time']:.2f}s ({test['degradation']['first_token_time']:+.1f}%)")
            print(f"   └─ Requests/sec: {test['requests_per_second']:.2f} ({test['degradation']['requests_per_second']:+.1f}%)")
        
        summary = analysis["summary"]
        if summary:
            print(f"\n📋 Summary:")
            print(f"   Average tokens/sec degradation: {summary['avg_tokens_per_second_degradation']:+.1f}%")
            print(f"   Average first token time degradation: {summary['avg_first_token_time_degradation']:+.1f}%")
            print(f"   Average success rate: {summary['avg_success_rate']:.1f}%")
            
            if summary['performance_acceptable']:
                print(f"\n✅ PERFORMANCE VALIDATION PASSED")
                print(f"   Concurrent clients perform within acceptable limits.")
            else:
                print(f"\n❌ PERFORMANCE VALIDATION FAILED")
                print(f"   Significant degradation detected with concurrent clients.")
        
        if analysis["degradation_detected"]:
            print(f"\n⚠️  WARNING: Performance degradation detected!")
            print(f"   Consider optimizing server configuration or reducing concurrency.")


async def main():
    parser = argparse.ArgumentParser(description="Performance testing for concurrent LLM clients")
    parser.add_argument("--host", default="127.0.0.1", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--max-tokens", type=int, default=64, help="Maximum tokens per request")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--output", help="Save results to JSON file")
    
    args = parser.parse_args()
    
    print("🚀 Starting Performance Validation Test")
    print(f"   Server: {args.host}:{args.port}")
    print(f"   Max tokens: {args.max_tokens}")
    print(f"   Temperature: {args.temperature}")
    
    config = GenerationConfig(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=0.95
    )
    
    validator = PerformanceValidator(args.host, args.port)
    
    # Run baseline test
    baseline = await validator.run_baseline_test(config)
    
    # Run concurrent tests
    concurrent_results = await validator.run_concurrent_tests(config)
    
    # Analyze results
    analysis = validator.analyze_performance_degradation(baseline, concurrent_results)
    
    # Print report
    validator.print_analysis_report(analysis)
    
    # Save results if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump({
                "baseline": baseline,
                "concurrent_results": concurrent_results,
                "analysis": analysis
            }, f, indent=2)
        print(f"\n💾 Results saved to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
