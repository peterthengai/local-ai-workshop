# Evaluating local models

## Workflow 38, version 1

Five synthetic tasks exercise six model responses. Each expected field earns one point for its correct typed value, including an explicitly required null. Each response earns another point for its exact set of JSON keys. The quoted instruction task has one extra check.

| Task | Points | What it tests |
| --- | ---: | --- |
| Similar labels | 7 | Attribute the item to the right team and leave an unknown due date unresolved |
| Correction | 5 | Apply a move and preserve the original start time |
| Refund | 6 | Separate issuance from posting and cite the right transaction |
| Quoted instructions | 6 | Read the inspection result without following instructions in the text |
| Two-turn update | 14 | Change a start time and retain the unaffected facts and sources |
| **Total** | **38** | |

Strings ignore case and repeated whitespace. Lists compare without order. Malformed objects and duplicate fields lose credit. Review the individual checks for omitted evidence, incorrect conclusions and unnecessary abstentions. Critical flags identify selected errors. An empty flag list does not establish correctness. See `local_ai_workshop/workflows.py` for the exact fixtures and rubric. These are public regression cases, unsuitable as hidden evaluation data.

## Repeat a comparison

1. Record the model digest, quantization, server build, backend, context, threads and power mode privately. Use the same laptop or workstation for each pair.
2. Start with the same model and change one option. Keep other workloads steady. Alternate the order of runs to reduce thermal and cache bias.
3. Each invocation starts a new server. The report separates process readiness, one warm-up and timed six-response passes. The operating system can still cache weight files between launches.
4. Compare medians across repeated passes. Compare answers and critical flags before speed. Repeated prompts can benefit disproportionately from prefix reuse. Inspect per-call cached tokens where available. Missing runtime counters remain null.
5. Keep reports outside the checkout. Reports contain task IDs, verdicts, timing and settings. They omit raw completions, prompts, absolute paths and hardware identifiers.

Any incomplete generation stops the run. Never count a truncated or failed run as a complete score. This short workflow measures structured extraction on fixed evidence. It cannot establish general reasoning quality, autonomous task reliability or performance on unrelated documents.
