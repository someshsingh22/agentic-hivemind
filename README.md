# agentic-hivemind

Code for the Agentic Hivemind paper. `ssh/` turns a bank of hypotheses into deduplicated features and frozen
statistical tests. Once an annotated CSV has the feature columns, it reports **SSH** (statistically significant hypotheses).

```
define features & tests -> deduplicate measurements -> annotate rows (external) -> run tests -> report SSH
     ssh decompose               ssh dedup                                          ssh test
```

1. **decompose**: a [pi](https://www.npmjs.com/package/@earendil-works/pi-coding-agent) agent (Sonnet 5.5) per
   hypothesis. It inspects the dataset, then answers through a terminating `submit` tool (`ssh/submit.ts`) whose
   arguments must match `ssh/schema.json`. Strict tool decoding is on, and pi returns validation errors to the model.
   The answer has reusable *features* (`name, dtype, definition, source_columns, kind=code|prompt, spec`) and a *relationship*:
   H0/H1, an OLS formula, the tested `term`, and the claimed `sign`.
   Sessions are saved in `runs/<env>/pi/sessions`.
2. **dedup**: embeds `name: definition` and runs complete-linkage clustering on cosine distance. Features from the same
   hypothesis, with different dtypes, or with different original source-column sets never merge.
   Column order is ignored; derived features list the union of their original input columns.
   Formulas are rewritten to canonical names. Output: `plan.json` with the feature registry and frozen tests.
   This is similarity-based deduplication, not verified measurement equivalence.
3. **test**: fits OLS with cluster-robust SEs by the env `group` (HC1 if there is none). It applies Holm correction
   across testable hypotheses. `ssh` means `p_holm <= alpha` and the coefficient sign matches the claim.

All parameters are in `config.yaml`: models, thinking effort, embedding model, threshold, alpha, seed, and sample size.
Datasets are in `envs/<env>.yaml`: target, group, CSV, hypotheses JSON, and a column description.
Secrets are read from env vars (see `.env.example`).

`ssh/categorizer.yaml` contains a hypothesis-level feature-planning prompt adapted from the
Data Analyst instructions in ExperiGen's `prod` configuration. It takes `{hypothesis}` and
`{data_description}` and defines features with explicit `code` versus `prompt` rules.
Unlike the reference analyst, it only plans features; it does not execute extraction or tests.
Run it separately; it does not change the existing decomposition, deduplication, or testing stages.
It uses the supplied dataset config's `data.dataset_description`, `target_column_name`, and
optional `environment.feature_data_description`, plus the actual CSV header and path.
Five hypotheses are sampled using `config.yaml`'s seed by default. Agent sessions run sequentially
(`agent.workers: 1`); `--n` changes the sample size, not concurrency.
Each invocation creates a new `runs/categorize-*/` directory containing the input snapshot,
per-hypothesis JSON, pi sessions, and aggregate `categorized.json`. There is no cache reuse.
The input snapshot includes both prompts. This integrated output is a new prompt version; earlier
feature-only runs remain unchanged. To process the entire supplied bank, use `--n=100`:

```bash
uv run python -m ssh categorize data/ssh_100.json data/cmv_random_balanced_2000.csv configs/cmv/cmv_balanced_2000.yaml --n=100
```

Both feature-planning prompts require `source_columns`, retained in canonical features and their members.
Older outputs without this field cannot be deduplicated under the source-column gate; source columns are
not inferred or backfilled. Preserve old outputs and use a separate run for newly generated plans.
Existing decomposition file-exists caching is unchanged.

```bash
uv run python -m ssh categorize data/ssh_100.json data/cmv_random_balanced_2000.csv configs/cmv/cmv_balanced_2000.yaml --n=5
```

The supplied dataset, hypothesis bank, and original dataset config are included at those paths.
The categorizer uses the explicit CSV argument, not the reference config's train/test split paths.

```bash
npm i -g @earendil-works/pi-coding-agent
cp .env.example .env                        # or: source /sensei-fs/users/someshs/secrets.sh
uv run python -m ssh decompose envs/cmv.yaml
uv run python -m ssh dedup envs/cmv.yaml
uv run python -m ssh test envs/cmv.yaml annotated.csv   # annotated.csv has one column per plan feature
```
