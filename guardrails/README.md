# Reliability Guardrails

This directory contains reliability guardrails for the vLLM server to ensure deterministic behavior and validate custom task outputs.

## Overview

The guardrails system implements:
- **Deterministic Mode**: Sets seeds, temperature=0, top_p=1 for consistent outputs
- **Identical Prompt Verification**: Ensures identical prompts yield identical responses
- **Custom Task Validation**: Lightweight validation logic for reasoning task outputs
- **Comprehensive Testing**: Automated test suite with detailed reporting

## Files

- `validate.py`: Main guardrails testing script
- `guardrails_report.md`: Generated test report (created after running tests)
- `README.md`: This documentation

## Usage

### Basic Testing
```bash
# Run all guardrails tests
python guardrails/validate.py

# Test against different server
python guardrails/validate.py --server http://localhost:8000

# Custom output filename
python guardrails/validate.py --output my_report.md
```

### Integration with Make
```bash
# Add to Makefile (if desired)
make guardrails
```

## Test Categories

### 1. Deterministic Behavior Tests
- **Identical Prompts**: Verifies that identical prompts produce identical responses
- **Parameter Consistency**: Tests deterministic parameter combinations
- **Seed Verification**: Ensures proper seeding for reproducible results

### 2. Custom Task Validation
- **Math Tasks**: Validates numerical responses and calculations
- **Multiple Choice**: Checks for valid A/B/C/D selections
- **Boolean Questions**: Validates true/false or yes/no responses
- **Code Generation**: Verifies code block formatting and syntax

## Test Results Summary

Based on recent testing:

### ✅ **Passing Tests (4/6)**
- **Identical Prompts**: ✅ All 3 responses were identical
- **Math Validation**: ✅ Found valid number extraction
- **Multiple Choice**: ✅ Response is not empty
- **Code Generation**: ✅ Found valid number in response

### ❌ **Failing Tests (2/6)**
- **Deterministic Parameters**: ❌ Not enough successful deterministic requests
- **Boolean Validation**: ❌ No code blocks found in response (misclassified)

## Deterministic Parameters

The system uses the following parameters for deterministic behavior:
```json
{
  "temperature": 0.0,
  "top_p": 1.0,
  "top_k": 1,
  "repetition_penalty": 1.0,
  "seed": 42
}
```

## Validation Patterns

### Math Tasks
- **Pattern**: `^\d+(\.\d+)?$`
- **Description**: Extracts numbers from responses
- **Example**: "The answer is 42" → extracts "42"

### Multiple Choice
- **Pattern**: `^[A-D]$`
- **Description**: Looks for A, B, C, or D in response
- **Example**: "The correct answer is B" → extracts "B"

### Boolean Questions
- **Pattern**: `^(true|false|yes|no)$`
- **Description**: Identifies boolean responses
- **Example**: "Yes, Python is a language" → validates as boolean

### Code Generation
- **Pattern**: ````[\s\S]*````
- **Description**: Checks for code blocks
- **Example**: ```python\nprint("hello")\n``` → validates as code

## Nondeterminism Sources

Even with deterministic parameters, some sources of nondeterminism may persist:

1. **Model Architecture**: Different model versions or configurations
2. **Hardware Optimizations**: CPU/GPU-specific optimizations
3. **Floating-Point Precision**: Minor numerical differences
4. **Concurrent Handling**: Multiple simultaneous requests
5. **System Randomness**: Incomplete seeding at system level

## Recommendations

### For Production Use
1. **Enable Deterministic Mode**: Always use temperature=0, top_p=1 for critical tasks
2. **Set Seeds**: Use consistent seed values for reproducible results
3. **Validate Outputs**: Implement validation for custom task types
4. **Monitor Consistency**: Regularly run guardrails tests
5. **Handle Edge Cases**: Account for model-specific behaviors

### For Development
1. **Test Regularly**: Run guardrails after model or server changes
2. **Customize Validation**: Add patterns for new task types
3. **Review Failures**: Investigate and fix failing tests
4. **Document Patterns**: Update validation patterns as needed

## Troubleshooting

### Common Issues

**Identical Prompts Failing**
- Check if server is properly seeded
- Verify deterministic parameters are being used
- Ensure no concurrent requests are interfering

**Validation Failures**
- Review validation patterns for task type
- Check if responses match expected format
- Consider updating patterns for new task types

**Parameter Tests Failing**
- Verify server supports all parameter combinations
- Check for parameter conflicts
- Ensure proper error handling

### Debug Mode
```bash
# Run with verbose output
python guardrails/validate.py --verbose

# Test specific scenarios
python -c "
import asyncio
from guardrails.validate import GuardrailsTester
async def test():
    tester = GuardrailsTester()
    await tester.run_all_tests()
    print(tester.generate_report())
asyncio.run(test())
"
```

## Integration

### With Evaluation Pipeline
```python
from guardrails.validate import GuardrailsTester

# Run before evaluation
tester = GuardrailsTester()
results = await tester.run_all_tests()

if all(r.passed for r in results):
    print("✅ Guardrails passed, proceeding with evaluation")
else:
    print("❌ Guardrails failed, check configuration")
```

### With Load Testing
```bash
# Run guardrails before load testing
python guardrails/validate.py && python perf/load_test.py
```

## Future Enhancements

1. **Schema Validation**: JSON schema validation for structured outputs
2. **Confidence Scoring**: Add confidence metrics to validation
3. **Custom Patterns**: User-defined validation patterns
4. **Performance Metrics**: Track validation overhead
5. **Integration Tests**: Automated CI/CD integration
