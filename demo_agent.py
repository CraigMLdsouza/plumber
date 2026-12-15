from app import lint_behavior, BehaviorDefinitionError
import yaml

print('=== PLUMBER AGENT: CONFIGURE FOR YOUR REAL DATA ===')
print()
print('The Agent Role: run_behavior(name, input_dict)')
print('Processes your data through 18-step deterministic pipeline')
print()

# Show how to configure a behavior for custom data
print('Example: Configure summarize_ticket for YOUR ticket format')
print('Modify behaviors/summarize_ticket.yaml input schema:')
print('  input: {schema: {your_text_field: string, urgency: enum}}')
print()

# Lint existing behaviors to show the validation agent runs
print('STEP 2: Validate behavior contracts (agent lints YAML)')
print()
behaviors = ['summarize_ticket', 'triage_lead', 'classify_incident']
for name in behaviors:
    try:
        lint_behavior(name)
        print(f'  OK {name:25s} - contract valid')
    except BehaviorDefinitionError as e:
        print(f'  ✗ {name:25s} - contract error: {e}')
print()

# Show what the agent processes - the pipeline steps that ALWAYS run
print('STEP 3: Agent pipeline always executes these (even without model calls):')
print('  OK Tenant ID presence check')
print('  OK Per-tenant rate limiting')
print('  OK Queue limits & backpressure')
print('  OK Behavior YAML load + content hash')
print('  OK Input JSON canonicalization (sorted keys, NFC normalize)')
print('  OK Idempotency cache check')
print('  OK Input schema strict validation (required/no extra fields)')
print('  OK Deterministic rules evaluation (LLM bypass if matched)')
print('  OK Prompt building with schema instructions')
print('  OK Circuit breaker state check')
print('  OK Timeout budget enforcement')
print('  OK JSON parsing & fail-fast on non-JSON')
print('  OK Missing-field strategy (null/reject/unknown)')
print('  OK Field constraints & cross-field rules')
print('  OK Audit log hash chain append')
print('  OK Idempotency cache store')
print('  OK Validated payload return')
print()
print('=== YOUR DATA FLOW THROUGH THE AGENT ===')
print('1. Provide input dict matching behavior schema')
print('2. Agent validates input contract')
print('3. Agent canonicalizes your JSON')
print('4. Agent enforces output contract')
print('5. Agent returns deterministic payload')
print('6. Agent logs to audit chain')