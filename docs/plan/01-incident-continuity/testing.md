# Verification and decision rules

[Overview](overview.md)

## Local checks

Run from the repository root. The first command needs cached UV packages. The second uses the project environment. Include each new test module as it lands. Use the same static checks in every phase. Compile touched Python with UV, check shell syntax with bash -n, run git diff --check and use configured lint and type checks where available.

```sh
uv run --offline --no-project --with httpx --with pytest pytest --noconftest -q tests/test_emergency_mock.py
PYTHONPATH=scripts uv run python -m pytest -q tests/test_emergency_mock.py tests/test_typically_plan.py tests/test_typically_job.py tests/test_typically_deploy.py
```

Run each phase's runtime check in addition to local checks. Keep derived data under .context/tmp. Save the reproducible recipe, hashes, score tables, failures and decisions in the experiment report. Never put credentials in evidence.

## Counting rules

Use all configured classes for per-task macro-F1, with zero for undefined F1. Include null in the argmax. A null on a labeled case is an error and counts toward abstention. Report accuracy, class support, confusion, NLL, multiclass Brier and 15-bin ECE. Use pcdm/metrics.py for existing definitions. Do not pool questions or average away the uncertainty class.

| Continuity measure | Numerator | Denominator |
| --- | --- | --- |
| False merge | Predict same on separate | Gold separate |
| False split | Predict separate on same | Gold same |
| Unsupported link | Predict same on insufficient | Gold insufficient |
| Transition success | Both predictions match their respective answers | Comparisons with changed gold |
| Stable accuracy gain | Corrected cases minus regressions | Changed inputs with unchanged gold |

Print counts with rates. Mark empty denominators unavailable. For each checkpoint, require the same predicted label on identical inputs. Flag numerical differences and inspect near ties. Report uncertainty precision and recall, and contradictions such as same incident with different scenario.

## Interpretation

Compare each specialist to the base on the same inputs. For context benefit, keep weights fixed and use the stable and transition groups separately. Show episode-level differences and paired 95% bootstrap intervals resampling whole episodes together. Ten test episodes and one training seed give exploratory evidence. Report the challenge set separately.

Recommend a specialist for further demo work only if it improves primary macro-F1 over the same-view base without increasing false merges or unsupported links on the frozen test, and the challenge supports the direction. Prefer history only if it also resolves more challenge cases correctly than the pair approach on the same underlying incidents without increasing these errors. Use full-evidence incident truth for this latter comparison on resolvable cases. Report pair uncertainty as unresolved, never as a false split. If evidence conflicts, report inconclusive. Publish valid experimental results even when negative. Invalid or incomplete measurements block release.
