# aim1 v2: changes made after the OSF registration and before any choice data were read

Main registration: https://osf.io/svm78. Frozen-list registration: https://osf.io/3dcvy.
v1: tag `aim1-prereg-v1`, commit `bc0692831bab982c24f0446f63ac1a5a6b77b390` (cited in the registration).
v2: tag `aim1-postreg-v2`, commit `11579a0f7ee5db0250b0c317f42591f6524d609b` (recorded in the frozen-list registration).

v2 implements parts of the registered plan that v1 did not implement. No hypothesis, threshold,
model, competitor or decision rule was changed. Registered constants are kept in
`aim1/registered_rules.json`.

| Registered text (field of the registration) | v1 | v2 |
| --- | --- | --- |
| Missing data, rule 1: H3 stays confirmatory only with at least N_min sessions | not implemented | `h3` records the number of sessions in `h3_meta.json`; `conclude` labels the conclusion exploratory below `n_min_sessions` |
| Missing data, rule 2: matches with missing rounds, or whose length differs across the participants of a session, are dropped and listed; a session with more than 10% such matches is dropped | flagged only | `prep` applies the rule and writes `data_problems.csv` |
| Missing data, rule 3: sessions are clustered by session when length sequences cannot be identified | not implemented | optional `cluster` column in the frozen inclusion list (decided at the freeze from design information only); `prep` makes each such session its own cluster |
| Missing data, rule 4: only consecutive matches enter H1 and H2 | implemented | unchanged |
| Reliability and Robustness Testing: three H1 checks | not implemented | `h1` writes `h1_robustness.csv` |
| Reliability and Robustness Testing: direction rule, including the leave-one-paper-out rule | not implemented | `robust` writes leave-one-paper-out results per competitor; `conclude` applies the rule and writes `robust_direction_checks.csv` |
| Inference criteria: conclusions fixed in advance | not implemented | `conclude` writes `conclusion.json` |
| Assumption Violation/Model Non-Convergence: four checks; 50 starts and 60 nodes; Nelder-Mead; a model still failing is marked not converged and every H3 comparison involving it is inconclusive | checks printed, no escalation | `fit` applies the procedure and writes `convergence.csv`; `h3` treats comparisons involving a non-converged model as inconclusive |

Also new: `fkr-convert` stops when a session of the frozen list is not in the data file (for example
after a spreadsheet program changed the session ids), instead of silently dropping it.

## Choices the registered text leaves open, fixed before any choice data were read

1. Convergence checks. With `convergence_mode = "literal"` (default) the registered text is applied
   as written: the raw gradient is used, and a parameter at a bound fails the check. The alternative
   `"clarified"` uses the projected gradient (a component at an active bound that points out of the
   parameter space counts as zero) and reports a parameter at a bound without failing the check. It
   is used only if this clarification is registered before the choice data are read. The literal
   rule never makes support easier; when an estimate lies on a natural boundary of the parameter
   space (for example the prediction cache's learning rate at 0 when the planner generated the
   data), it can turn a comparison into an inconclusive one.
2. "Matches remaining in the session" and "rounds played before the match" are counted per
   participant over the included matches; all participants of a session play the same matches.
3. Missing rounds are checked per participant and match. A participant's match that lacks its last
   round has a shorter length than the others, so it is treated as a length disagreement and the
   match is dropped for every participant of the session.
4. The direction rule compares the sign of each competitor's dBIC (in the cross-validation check,
   the summed held-out log-likelihood difference) with its sign in the main analysis. Re-clustering
   by treatment (check 1) leaves dBIC unchanged, so check 1 cannot produce a reversal; its verdict is
   reported.
5. The leave-one-paper-out refits and the 1.5 times nodes refit start from the main estimates (one
   start each, as in v1) and keep the main fit's convergence status.
6. When the confirmatory sample has fewer than N_min sessions, `conclude` still applies the decision
   rules but labels the result exploratory.
