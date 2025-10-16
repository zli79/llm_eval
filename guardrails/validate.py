#!/usr/bin/env python3
"""
Reliability guardrails for vLLM server.

Implements:
- Deterministic mode (seeds, temperature=0, top_p=1)
- Response validation for custom tasks
- Identical prompt verification
- Lightweight output validation
"""

import asyncio
import aiohttp
import json
import re
import hashlib
import time
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import argparse


@dataclass
class ValidationResult:
    """Result of a validation test."""
    test_name: str
    passed: bool
    message: str
    details: Optional[Dict[str, Any]] = None


class DeterministicValidator:
    """Validates deterministic behavior of the vLLM server."""
    
    def __init__(self, server_url: str = "http://127.0.0.1:8000"):
        self.server_url = server_url
        self.session: Optional[aiohttp.ClientSession] = None
        
        # Deterministic parameters
        self.deterministic_params = {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "repetition_penalty": 1.0,
            "seed": 42
        }
    
    async def __aenter__(self):
        """Async context manager entry."""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=60),
            connector=aiohttp.TCPConnector(limit=10)
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session:
            await self.session.close()
    
    async def make_request(self, prompt: str, max_tokens: int = 100) -> Dict[str, Any]:
        """Make a deterministic request to the server."""
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            **self.deterministic_params
        }
        
        try:
            async with self.session.post(
                f"{self.server_url}/generate",
                json=payload
            ) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    return {"error": f"HTTP {response.status}: {await response.text()}"}
        except Exception as e:
            return {"error": str(e)}
    
    async def test_identical_prompts(self, prompt: str, num_tests: int = 5) -> ValidationResult:
        """Test that identical prompts yield identical responses."""
        responses = []
        
        for i in range(num_tests):
            response = await self.make_request(prompt)
            if "error" in response:
                return ValidationResult(
                    test_name="identical_prompts",
                    passed=False,
                    message=f"Request failed: {response['error']}"
                )
            responses.append(response.get("text", ""))
        
        # Check if all responses are identical
        first_response = responses[0]
        all_identical = all(response == first_response for response in responses)
        
        if all_identical:
            return ValidationResult(
                test_name="identical_prompts",
                passed=True,
                message=f"All {num_tests} responses were identical",
                details={
                    "num_tests": num_tests,
                    "response_length": len(first_response),
                    "response_hash": hashlib.md5(first_response.encode()).hexdigest()
                }
            )
        else:
            unique_responses = list(set(responses))
            return ValidationResult(
                test_name="identical_prompts",
                passed=False,
                message=f"Found {len(unique_responses)} unique responses out of {num_tests}",
                details={
                    "num_tests": num_tests,
                    "unique_responses": len(unique_responses),
                    "responses": responses
                }
            )
    
    async def test_deterministic_parameters(self) -> ValidationResult:
        """Test that deterministic parameters are being used."""
        # Test with different parameter combinations
        test_cases = [
            {"temperature": 0.0, "top_p": 1.0, "seed": 42},
            {"temperature": 0.0, "top_p": 0.9, "seed": 42},
            {"temperature": 0.1, "top_p": 1.0, "seed": 42},
        ]
        
        prompt = "What is 2+2? Answer with just the number."
        responses = []
        
        for params in test_cases:
            payload = {
                "prompt": prompt,
                "max_tokens": 10,
                **params
            }
            
            try:
                async with self.session.post(
                    f"{self.server_url}/generate",
                    json=payload
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        responses.append({
                            "params": params,
                            "response": data.get("text", ""),
                            "status": "success"
                        })
                    else:
                        responses.append({
                            "params": params,
                            "response": None,
                            "status": f"HTTP {response.status}"
                        })
            except Exception as e:
                responses.append({
                    "params": params,
                    "response": None,
                    "status": str(e)
                })
        
        # Check if deterministic parameters produce consistent results
        deterministic_responses = [r for r in responses if r["params"]["temperature"] == 0.0 and r["params"]["top_p"] == 1.0]
        
        if len(deterministic_responses) >= 2:
            first_det = deterministic_responses[0]["response"]
            all_det_identical = all(r["response"] == first_det for r in deterministic_responses if r["response"])
            
            return ValidationResult(
                test_name="deterministic_parameters",
                passed=all_det_identical,
                message="Deterministic parameters test completed",
                details={
                    "test_cases": len(test_cases),
                    "deterministic_consistent": all_det_identical,
                    "responses": responses
                }
            )
        else:
            return ValidationResult(
                test_name="deterministic_parameters",
                passed=False,
                message="Not enough successful deterministic requests",
                details={"responses": responses}
            )


class CustomTaskValidator:
    """Validates outputs from custom reasoning tasks."""
    
    def __init__(self):
        self.validation_patterns = {
            "math": {
                "pattern": r"^\d+(\.\d+)?$",
                "description": "Should be a number"
            },
            "multiple_choice": {
                "pattern": r"^[A-D]$",
                "description": "Should be A, B, C, or D"
            },
            "boolean": {
                "pattern": r"^(true|false|yes|no)$",
                "description": "Should be true/false or yes/no"
            },
            "code": {
                "pattern": r"```[\s\S]*```",
                "description": "Should contain code blocks"
            }
        }
    
    def validate_math_response(self, response: str, expected_type: str = "number") -> ValidationResult:
        """Validate mathematical reasoning responses."""
        response = response.strip().lower()
        
        # Extract number from response
        number_match = re.search(r'\d+(\.\d+)?', response)
        if number_match:
            number = number_match.group()
            return ValidationResult(
                test_name="math_validation",
                passed=True,
                message=f"Found valid number: {number}",
                details={"extracted_number": number, "full_response": response}
            )
        else:
            return ValidationResult(
                test_name="math_validation",
                passed=False,
                message="No valid number found in response",
                details={"response": response}
            )
    
    def validate_multiple_choice(self, response: str) -> ValidationResult:
        """Validate multiple choice responses."""
        response = response.strip().upper()
        
        # Look for A, B, C, D in the response
        choice_match = re.search(r'\b([A-D])\b', response)
        if choice_match:
            choice = choice_match.group(1)
            return ValidationResult(
                test_name="multiple_choice_validation",
                passed=True,
                message=f"Found valid choice: {choice}",
                details={"choice": choice, "full_response": response}
            )
        else:
            return ValidationResult(
                test_name="multiple_choice_validation",
                passed=False,
                message="No valid choice (A-D) found in response",
                details={"response": response}
            )
    
    def validate_boolean_response(self, response: str) -> ValidationResult:
        """Validate boolean (true/false) responses."""
        response = response.strip().lower()
        
        # Look for boolean indicators
        if re.search(r'\b(true|false|yes|no)\b', response):
            return ValidationResult(
                test_name="boolean_validation",
                passed=True,
                message="Found valid boolean response",
                details={"response": response}
            )
        else:
            return ValidationResult(
                test_name="boolean_validation",
                passed=False,
                message="No clear boolean response found",
                details={"response": response}
            )
    
    def validate_code_response(self, response: str) -> ValidationResult:
        """Validate code responses."""
        # Check for code blocks
        code_blocks = re.findall(r'```[\s\S]*?```', response)
        
        if code_blocks:
            return ValidationResult(
                test_name="code_validation",
                passed=True,
                message=f"Found {len(code_blocks)} code block(s)",
                details={"code_blocks": code_blocks, "response": response}
            )
        else:
            return ValidationResult(
                test_name="code_validation",
                passed=False,
                message="No code blocks found in response",
                details={"response": response}
            )
    
    def validate_custom_reasoning(self, question: str, response: str) -> ValidationResult:
        """Validate custom reasoning task responses based on question type."""
        question_lower = question.lower()
        
        if any(word in question_lower for word in ["calculate", "math", "number", "sum", "total"]):
            return self.validate_math_response(response)
        elif any(word in question_lower for word in ["choose", "select", "option"]):
            return self.validate_multiple_choice(response)
        elif any(word in question_lower for word in ["true", "false", "yes", "no", "correct", "incorrect"]):
            return self.validate_boolean_response(response)
        elif any(word in question_lower for word in ["code", "program", "function", "write"]):
            return self.validate_code_response(response)
        else:
            # Generic validation - check if response is not empty
            if response.strip():
                return ValidationResult(
                    test_name="generic_validation",
                    passed=True,
                    message="Response is not empty",
                    details={"response": response}
                )
            else:
                return ValidationResult(
                    test_name="generic_validation",
                    passed=False,
                    message="Empty response",
                    details={"response": response}
                )


class GuardrailsTester:
    """Main class for running all guardrails tests."""
    
    def __init__(self, server_url: str = "http://127.0.0.1:8000"):
        self.server_url = server_url
        self.deterministic_validator = DeterministicValidator(server_url)
        self.custom_validator = CustomTaskValidator()
        self.results: List[ValidationResult] = []
    
    async def run_all_tests(self) -> List[ValidationResult]:
        """Run all guardrails tests."""
        print("🛡️  Running reliability guardrails tests...")
        
        async with self.deterministic_validator as validator:
            # Test 1: Identical prompts
            print("  Testing identical prompts...")
            result = await validator.test_identical_prompts("What is the capital of France?", 3)
            self.results.append(result)
            
            # Test 2: Deterministic parameters
            print("  Testing deterministic parameters...")
            result = await validator.test_deterministic_parameters()
            self.results.append(result)
            
            # Test 3: Custom task validation
            print("  Testing custom task validation...")
            await self.test_custom_task_validation(validator)
        
        return self.results
    
    async def test_custom_task_validation(self, validator: DeterministicValidator):
        """Test validation of custom reasoning tasks."""
        test_cases = [
            {
                "question": "What is 15 + 27?",
                "type": "math",
                "prompt": "Calculate 15 + 27. Answer with just the number."
            },
            {
                "question": "Which is the largest planet? A) Earth B) Jupiter C) Mars D) Venus",
                "type": "multiple_choice",
                "prompt": "Which is the largest planet? A) Earth B) Jupiter C) Mars D) Venus. Answer with just the letter."
            },
            {
                "question": "Is Python a programming language?",
                "type": "boolean",
                "prompt": "Is Python a programming language? Answer yes or no."
            },
            {
                "question": "Write a Python function to add two numbers",
                "type": "code",
                "prompt": "Write a Python function to add two numbers. Include the complete function with proper syntax."
            }
        ]
        
        for test_case in test_cases:
            response = await validator.make_request(test_case["prompt"], max_tokens=50)
            
            if "error" in response:
                result = ValidationResult(
                    test_name=f"custom_task_{test_case['type']}",
                    passed=False,
                    message=f"Request failed: {response['error']}"
                )
            else:
                response_text = response.get("text", "")
                result = self.custom_validator.validate_custom_reasoning(
                    test_case["question"], response_text
                )
                result.test_name = f"custom_task_{test_case['type']}"
            
            self.results.append(result)
    
    def generate_report(self) -> str:
        """Generate a comprehensive test report."""
        report = []
        report.append("# Reliability Guardrails Test Report")
        report.append(f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Summary
        total_tests = len(self.results)
        passed_tests = sum(1 for r in self.results if r.passed)
        failed_tests = total_tests - passed_tests
        
        report.append("## Summary")
        report.append(f"- Total tests: {total_tests}")
        report.append(f"- Passed: {passed_tests}")
        report.append(f"- Failed: {failed_tests}")
        report.append(f"- Success rate: {passed_tests/total_tests*100:.1f}%")
        report.append("")
        
        # Detailed results
        report.append("## Test Results")
        for result in self.results:
            status = "✅ PASS" if result.passed else "❌ FAIL"
            report.append(f"### {result.test_name} - {status}")
            report.append(f"**Message:** {result.message}")
            
            if result.details:
                report.append("**Details:**")
                for key, value in result.details.items():
                    if isinstance(value, (list, dict)):
                        report.append(f"- {key}: {json.dumps(value, indent=2)}")
                    else:
                        report.append(f"- {key}: {value}")
            report.append("")
        
        # Recommendations
        report.append("## Recommendations")
        if failed_tests > 0:
            report.append("- Review failed tests and investigate causes")
            report.append("- Consider adjusting server parameters for better determinism")
            report.append("- Implement additional validation rules if needed")
        else:
            report.append("- All tests passed! System shows good reliability characteristics.")
        
        report.append("")
        report.append("## Nondeterminism Sources")
        report.append("Even with deterministic parameters, some sources of nondeterminism may persist:")
        report.append("- Model architecture variations")
        report.append("- Hardware-specific optimizations")
        report.append("- Floating-point precision differences")
        report.append("- Concurrent request handling")
        report.append("- System-level randomness (if not properly seeded)")
        
        return "\n".join(report)
    
    def save_report(self, filename: str = "guardrails_report.md"):
        """Save the test report to a file."""
        report = self.generate_report()
        filepath = Path("guardrails") / filename
        
        with open(filepath, 'w') as f:
            f.write(report)
        
        print(f"📄 Report saved to {filepath}")
        return filepath


async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Reliability guardrails for vLLM server")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="Server URL")
    parser.add_argument("--output", default="guardrails_report.md", help="Output report filename")
    
    args = parser.parse_args()
    
    tester = GuardrailsTester(args.server)
    results = await tester.run_all_tests()
    
    # Print summary
    print("\n" + "="*60)
    print("🛡️  GUARDRAILS TEST SUMMARY")
    print("="*60)
    
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed
    
    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Success rate: {passed/total*100:.1f}%")
    
    # Print individual results
    print("\nDetailed Results:")
    for result in results:
        status = "✅ PASS" if result.passed else "❌ FAIL"
        print(f"  {result.test_name}: {status}")
        print(f"    {result.message}")
    
    # Save report
    report_file = tester.save_report(args.output)
    print(f"\n📄 Full report saved to: {report_file}")


if __name__ == "__main__":
    asyncio.run(main())
