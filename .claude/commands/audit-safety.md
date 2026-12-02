Audit the file `$ARGUMENTS` for clinical safety compliance:
1. Verify all deterministic code gates (eGFR < 30, Warfarin + NSAID) are enforced in Python, not only in prompts.
2. Verify tool error wrappers distinguish `empty_result` from `access_failure`.
3. Output a concise PASS / FAIL checklist with line numbers.
