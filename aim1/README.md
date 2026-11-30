# Aim 1: a preregistered test of the prediction cache in the meta-data

This folder holds the analysis code for Aim 1, a preregistered secondary analysis of first-round choices in indefinitely repeated prisoner's dilemmas. It asks whether people carry a prediction of how long relationships last (a *prediction cache*) from one match to the next, or only a record of what cooperation has paid. The data are the δ > 0 sessions compiled by Fudenberg & Karreskog Rehbinder (2024), without the Dal Bó & Fréchette (2011) sessions analysed in the first study of this repository.

- Main registration: https://osf.io/svm78 (hypotheses, models, decision rules, robustness checks, exploratory analyses). The registered text is also in [`../aim1_preregistration/prereregistration.txt`](../aim1_preregistration/prereregistration.txt).
- Frozen-list registration: https://osf.io/3dcvy (inclusion list, chosen from design information only, and a clarification of the convergence checks, both before any choice data were read). Text in [`../aim1_preregistration/frozen_preregistration.txt`](../aim1_preregistration/frozen_preregistration.txt).
- Data access and exposure records: [`../aim1_preregistration/`](../aim1_preregistration/).
- Manuscript: in preparation.

## Code versions

| Tag | Commit | What it is |
| --- | --- | --- |
| `aim1-prereg-v1` | `bc06928` | Version cited in the main registration |
| `aim1-postreg-v2` | `11579a0` | Version cited in the frozen-list registration. Implements registered steps v1 lacked (missing-data rules, H1 robustness checks, convergence procedure, direction rule, conclusion); no hypothesis, model, threshold or decision rule changed. See [`CHANGES_v2.md`](CHANGES_v2.md) |
| `aim1-explore-v3` | `752adc5` | Adds the exploratory scripts, written after the confirmatory results were known |

The confirmatory results come from `aim1-postreg-v2`. Later commits change documentation and add exploratory code only.

## Results in brief

96 sessions from 14 papers, 1,506 participants, 35,578 first-round choices, 75 independent sequences of match lengths.

- **H3 (confirmatory):** the prediction cache fitted better than all six competitor specifications (z = 2.19 to 2.98, threshold 1.645, clustered by length sequence). Registered verdict for H3: support.
- **H1 (estimate):** after a partner who never cooperated, each extra round of the previous match was followed by 0.80 percentage points more first-round cooperation (95% CI [0.54, 1.05]).
- **Robustness:** refitting without the participant random intercept (check 5) reversed the comparison with both FKR reinforcement models and the aspiration model. Under the registered direction rule the **overall conclusion is inconclusive**.
- Exploratory and post hoc analyses (labelled as such) are reported in the manuscript.

## Data

The data are not redistributed. Download them from openICPSR (free account):

- Fudenberg & Karreskog Rehbinder (2024) replication package, https://doi.org/10.3886/E182668V1 (file `one_step_ahead_data.csv`)
- Dal Bó & Fréchette (2019) replication package, https://doi.org/10.3886/E231421V1 (file `dat_strat_oac.dta`; design columns only)

Put them under `data/raw/aim1/`. `data/raw/` and all output folders are git-ignored.

## Setup and tests

Run everything from the repository root.

```bash
pip install -r requirements.txt
python -m pytest -q aim1/tests
```

`explore_hb.py` also needs `pip install numpyro jax arviz`.

## Try the pipeline on simulated data (about 2 minutes)

```bash
python aim1/make_mock_rounds.py out_mock/rounds.csv --gen prediction_cache
python aim1/run_aim1.py prep     --rounds out_mock/rounds.csv --out out_mock
python aim1/run_aim1.py h1       --out out_mock
python aim1/run_aim1.py fit      --out out_mock --starts 3 --nodes 15
python aim1/run_aim1.py h3       --out out_mock
python aim1/run_aim1.py robust   --out out_mock --nodes-check --by-paper --cv --max-folds 3 --pooled
python aim1/run_aim1.py conclude --out out_mock
```

`--starts 3 --nodes 15` only saves time here. The real analysis uses the registered values in `registered_rules.json`.

## Reproduce the registered analysis

The order matters: stage 1 reads design columns only; the choice columns are read only after the inclusion list is frozen.

```bash
# Stage 1: design columns only (no c, opp_c)
python aim1/run_aim1.py fkr-structure --fkr data/raw/aim1/one_step_ahead_data.csv \
       --dbf2019 data/raw/aim1/dat_strat_oac.dta --out out
# The draft out/inclusion_draft.csv was checked against the original papers and saved as
# out/inclusion_frozen.csv, which was registered at https://osf.io/3dcvy
# (SHA-256 28a423073e5f98fdffdbf9496e0fad09edf352700a8ebdaf6ae91d26939ac4a0).
# A copy is in aim1_preregistration/inclusion_frozen.csv; copy it to out/ to run stage 2.

# Stage 2: choices, for the frozen sessions only
python aim1/run_aim1.py fkr-convert --fkr data/raw/aim1/one_step_ahead_data.csv \
       --frozen out/inclusion_frozen.csv --out out
python aim1/run_aim1.py prep     --rounds out/rounds.csv --out out --exclude-papers DF2011
python aim1/run_aim1.py h1       --out out
python aim1/run_aim1.py fit      --out out
python aim1/run_aim1.py h3       --out out
python aim1/run_aim1.py robust   --out out --nodes-check --by-paper --cv --pooled
python aim1/run_aim1.py conclude --out out        # writes out/conclusion.json
```

## Exploratory analyses

| Command | Registered? | What it does |
| --- | --- | --- |
| `run_aim1.py ppc --out out --sims 100` | Registered exploratory | Simulates each fitted model on the observed design and recomputes H1/H2 |
| `run_aim1.py explore --out out` | Registered exploratory (H4) | Prediction cache with a decreasing learning rate |
| `prep` without `--exclude-papers`, then `h1`, `fit`, `h3` into a separate folder | Registered exploratory | Pooled analysis including the Dal Bó & Fréchette (2011) sessions |
| `explore_aspiration_update.py --out out` | Registered exploratory | Aspiration level updated after each match (Karandikar et al., 1998) |
| `explore_hb.py --out out --parts recovery`, then `--parts fit` | Registered exploratory | Hierarchical Bayesian models with participant-level learning rates; parameter recovery first |
| `explore_hb.py ... --pop-rates kappa` | Deviation (sensitivity) | Belief rate κ at the population level, because the registered version did not converge |
| `explore_contrib.py --out out` | Post hoc | Decomposition of each comparison by paper and by length sequence |
| `explore_more.py --out out` | Post hoc | Fitted parameters; refits without Proto et al. (2019); a separate weight on the learned horizon |
| `pack_for_manuscript.py --out out` | Utility | Collects aggregate results (no choice data) into one zip |

Post hoc analyses were not registered and cannot change the registered conclusion.

## Files

| File | Purpose |
| --- | --- |
| `run_aim1.py` | Command-line entry point, one subcommand per step |
| `registered_rules.json` | Constants copied from the registration (starts, quadrature nodes, convergence checks, N_min, thresholds) |
| `fkr_package.py` | Two-stage reading of the FKR package; matching to the DBF (2019) package |
| `aim1_tools.py` | Data rules, length sequences, fitting and convergence, H1/H3, robustness, conclusion, simulation |
| `h3_recovery.py` | The seven models, the likelihood with a participant random intercept, the H3 statistic, pre-registration power simulations |
| `make_mock_rounds.py` | Simulated round-level data |
| `CHANGES_v2.md` | Each v2 change mapped to the registered text |
| `templates/` | Templates used when preparing the registrations |
| `tests/` | Model properties, the FKR worked example, two-stage reading, registered rules |

## Use of AI tools

The code in this folder was drafted with an AI assistant (Claude, Anthropic) and tested by the author on simulated data before any data were read, as stated in the registration. The author checked the analyses and results and is responsible for them.
