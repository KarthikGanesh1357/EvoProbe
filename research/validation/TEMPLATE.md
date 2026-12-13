# Validation Pre-Registration: <experiment name>

> Complete this **before** running the experiment. Do not edit the pre-registered
> criteria after seeing results; record deviations in a new section instead.

- **Date:**
- **Owner:**
- **Phase:**
- **Code version / commit:**

## 1. Question

What is being tested? (e.g. does adaptive sampling beat fixed sampling at equal budget?)

## 2. Hypotheses

- Primary hypothesis:
- Null / negative outcome we are willing to report:

## 3. Scenario manifest

List **all** scenarios that will be run. No scenario may be added to or removed from the
reported set after the fact without documenting why.

| Scenario ID | Generative hypothesis | Parameters | Observations | Budget | Seed(s) |
|-------------|-----------------------|------------|--------------|--------|---------|
|             |                       |            |              |        |         |

## 4. Metrics and thresholds

| Metric | Definition | Success threshold | Notes |
|--------|------------|-------------------|-------|
|        |            |                   |       |

## 5. Identifiability safeguards

How will weak identifiability be detected and reported? What is the rule for declaring
a result `indeterminate` rather than favoring a hypothesis?

## 6. Fairness controls

Confirm fixed and adaptive arms share identical scenarios, budgets, and seeds.

## 7. Negative-result policy

State that null and negative results will be reported and retained, not hidden.

## 8. Results

Fill in after running. Include provenance labels and uncertainty. Report every scenario
from section 3, including unfavorable ones.

## 9. Deviations from pre-registration

Document any change from the plan above and why.
