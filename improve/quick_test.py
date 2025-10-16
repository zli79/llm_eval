#!/usr/bin/env python3
"""
Quick test to get real numbers for the report.
"""

import asyncio
import aiohttp
import json
import random
from pathlib import Path

async def quick_test():
    """Run a quick test to get baseline numbers."""
    server_url = "http://127.0.0.1:8000"
    
    # Load a small sample of test data
    with open('data/test_data.json', 'r') as f:
        test_data = json.load(f)
    
    # Use first 10 examples for quick test
    sample_data = test_data[:10]
    
    print(f"🧪 Running quick test on {len(sample_data)} examples...")
    
    async with aiohttp.ClientSession() as session:
        # Test baseline (single inference, temperature=0.0)
        baseline_correct = 0
        baseline_total = len(sample_data)
        
        for item in sample_data:
            context = item['context']
            choices = item['choices']
            true_label = item['label']
            
            prompt = f"""Complete the following sentence by choosing the most appropriate ending:

{context}

Options:
A) {choices[0]}
B) {choices[1]}
C) {choices[2]}
D) {choices[3]}

Answer:"""
            
            try:
                async with session.post(
                    f"{server_url}/generate",
                    json={
                        "prompt": prompt,
                        "temperature": 0.0,
                        "max_tokens": 10,
                        "stop": ["\n", "Context:", "Options:"]
                    }
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        response_text = data.get("text", "").strip().upper()
                        
                        # Extract answer
                        prediction = 'A'
                        for char in response_text:
                            if char in 'ABCD':
                                prediction = char
                                break
                        
                        if prediction == chr(ord('A') + true_label):
                            baseline_correct += 1
                        
                        print(f"  Example: {prediction} (correct: {chr(ord('A') + true_label)})")
                    else:
                        print(f"  Error: HTTP {response.status}")
            except Exception as e:
                print(f"  Error: {e}")
        
        baseline_accuracy = baseline_correct / baseline_total
        
        print(f"\n📊 Results:")
        print(f"  Baseline Accuracy: {baseline_accuracy:.3f}")
        print(f"  Correct: {baseline_correct}/{baseline_total}")
        
        return {
            "baseline_accuracy": baseline_accuracy,
            "baseline_correct": baseline_correct,
            "baseline_total": baseline_total
        }

if __name__ == "__main__":
    results = asyncio.run(quick_test())
    
    # Save results
    with open('quick_test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to quick_test_results.json")
