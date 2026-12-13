# Methodology: <algorithm or model name>

> Copy this template into a new file, e.g. `research/methodology/wright_fisher_baseline.md`.
> Every major algorithm must have a completed note before it is merged.

- **Status:** draft | reviewed | approved
- **Owner:**
- **Phase:**
- **Related code:** `<backend path(s)>`
- **Related tests:** `<test path(s)>`
- **Model version:**

## 1. Biological question

What evolutionary question does this address? State it precisely and in one paragraph.

## 2. Generative model and parameters

Describe the process, the parameters (with symbols and units), and the time/generation
semantics. Include the equations where useful.

| Symbol | Meaning | Units | Range / prior |
|--------|---------|-------|---------------|
|        |         |       |               |

## 3. Likelihood / objective

Define the likelihood, or the objective for optimization. Explain why it is appropriate
and note any numerical-stability measures (e.g. log-space).

## 4. Priors and justification

List each prior, why it was chosen, and what happens under prior sensitivity analysis.

## 5. Assumptions (explicit, numbered)

1.
2.

## 6. Limitations and failure modes

What can go wrong? Where does the model break down? When is it unidentifiable?

## 7. Falsification / invalidation

What evidence would falsify or invalidate the use of this algorithm or model?

## 8. Validation cases

List analytic or known-result checks and the tests that implement them.

## 9. Provenance and uncertainty

State what provenance labels apply and how uncertainty is reported to users.
