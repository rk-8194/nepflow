# NEPFlow — Repository Agent Instructions

These instructions apply to the entire NEPFlow repository. Implement the assigned GitHub issue(s) or explicit user task, including all stated acceptance criteria. If a task is supplied in `task.md`, read it before acting.

## Read before acting

1. Read this file, the assigned issue and its comments, dependencies, relevant implementation plan under `.docs/plan/`, and the existing implementation and available validation artifacts.
2. Always read [Master PDD](.docs/MASTER_PDD.md) and [Codebase Architecture and Style PDD](.docs/CODEBASE_ARCHITECTURE_AND_STYLE_PDD.md). The architecture PDD governs all product code, tests, utilities and CLI changes.
3. Read the relevant stage PDDs in full before altering that stage or its contracts:
   - [Structure Generation](.docs/STRUCTURE_GENERATION_PDD.md), [Surface Generation](.docs/SURFACE_GENERATION_PDD.md), and [Magnetic Ordering Generation](.docs/MAGNETIC_ORDERING_GENERATION_PDD.md), as applicable.
   - [Selection](.docs/SELECTION_PDD.md) and [Information Entropy Glossary](.docs/INFORMATION_ENTROPY_GLOSSARY.md) for descriptor, entropy or selection work.
   - [VASP](.docs/VASP_PDD.md) for DFT preparation, labelling, recovery and resource management.
   - [Training](.docs/TRAINING_PDD.md) for training, validation, optimisation, promotion and shared scientific-job contracts.
   - The multiscale phase-field PDD, where present on the relevant branch, for multiscale work only.
4. Inspect the actual branch, working tree, affected call sites and tests. PDDs define required behaviour; historical implementation descriptions and future architecture are not proof of current capabilities. Report conflicts or missing prerequisites rather than inventing contracts.

## Workflow for every task

1. Identify the root cause or required capability, affected systems, ownership boundaries, dependencies and testable invariants.
2. Implement the complete scoped task, following the PDDs. Reuse existing implementations; avoid unnecessary abstractions, workarounds, fallbacks and unrelated changes.
3. Add static/package validation and explicit manual evidence for behavioural changes and scientific correctness. This repository does not maintain a regression-test suite; do not recreate one or claim coverage that was not run.
4. Perform all available static validation and applicable one-off package/import checks. Distinguish actual external-engine validation from local validation.
5. Inspect the final diff and changed-file list for correctness, regression risks, repository hygiene, and unintended or third-party modifications.
6. Report changes, files affected, validation commands and results, and unresolved issues, assumptions or manual verification required.

Do not commit, push, switch branches, merge, close issues or modify other repositories without explicit user authorisation for that operation. An explicit branch-edit request authorises only the requested scope. Preserve uncommitted user changes; never reset or discard them.

## Mandatory architecture and code quality

- All importable production code belongs under `src/nepflow/`. Keep domain/scientific logic, infrastructure/backend adapters, stage orchestration, workflow and CLI responsibilities separate. Dependency direction must follow the architecture PDD.
- Use one authoritative implementation per cross-cutting concern. Search for existing helpers, public contracts, units, identities, config parsing, logging, scheduling and persistence before adding anything. No duplicate schedulers, state stores or scientific helpers.
- Use typed, explicit domain models and narrow public interfaces. Prefer composition, dataclasses/enums where appropriate, small cohesive functions, descriptive names and pure scientific functions. Avoid untyped dictionary-shaped APIs, speculative abstractions, junk-drawer modules and implicit filesystem state.
- Follow Python 3.11+, PEP 8, the repository's Ruff and Pyright settings and existing naming conventions. Keep scientific comments and docstrings explaining assumptions, units, sign conventions, algorithms and non-obvious state transitions. Use the shared logger and error types.
- Prefer fail-fast behaviour. Never silently catch errors, substitute placeholder results or select scientifically different methods merely to continue. Only use explicitly designed, documented, distinguishable and tested fallbacks with provenance. Report missing dependencies or unsupported capabilities.
- Keep validation aligned with source ownership. Do not add broad lint/type suppressions or weaken acceptance criteria to make a task pass.

## Mandatory scientific correctness

- NEPFlow is chemical-system agnostic. Do not hardcode elements, concentrations, phases, crystal prototypes, potential cutoffs, physical constants specific to a material, executable paths or HPC site/account settings in generic code. Use explicit configuration, model metadata and validated engine capabilities. W–Cr is a test system, not a production default.
- Preserve requested and realised compositions, species order, structure identity, calculation identity, units and sign conventions. Record random seeds, scientific inputs, executable versions and artifact fingerprints. Distinguish scientific changes from resource-only changes.
- Use verified source data. Never fabricate energies, forces, virials, properties, optimiser observations or validation results. Do not infer scientific success from a successful process exit, a non-empty file, a file timestamp or a latest-run directory.
- Treat finalised datasets, trained model artifacts and accepted scientific results as immutable. Changes create new identities or explicit variants. Do not silently reuse results from incompatible inputs, models, versions or scientific protocols.
- Validate outputs semantically, distinguish execution failure from a scientifically measured failure, report uncertainty and applicability where required, and reject malformed, non-finite, incomplete or inconsistent data.
- Read the documentation for the actual external engine/version before modifying its input or output contracts. Do not invent VASP, GPUMD, NEP, Slurm or other engine commands, parameters or file formats.

## Mandatory HPC execution and workflow ownership

- Preserve the launcher-style workflow. `Scheduler`/`SlurmScheduler` are the sole scheduler authority; `StateStore` is the authoritative persistent state boundary. Use transactional state updates, atomic publication and explicit identities/attempts.
- Reconcile existing job IDs before submission. Respect independent launcher/worker walltimes, resource and concurrency limits, retry policies and `SelfResubmitExit`. A controller restart or deadline must not duplicate or cancel active workers. No untracked child Slurm submissions.
- Follow the shared scientific-job architecture as it is implemented under the relevant milestone: `job_library` owns versioned protocols, templates/drivers, parameter validation and input materialisation; engine adapters own commands and scientific interpretation; `hpc/scientific_jobs.py` owns tracked execution and reconciliation through shared scheduler/state contracts. Stages own scientific policy and scoring. Do not create parallel infrastructure or assume target modules exist before their prerequisite issues are complete.
- Training and Validation are successive stages of each candidate in a dataset-owned campaign, asynchronous within a batch. The optimiser updates only at the batch-wide evaluated-or-terminal-failed barrier, and the next batch is persisted before dispatch. Verified observations and promotion eligibility are distinct. Promote only actually trained, fully validated candidates passing mandatory gates; accuracy takes precedence over speed. Simulation is separate, consumes an explicit accepted model identity and calculates unknown quantities.
- Do not submit real HPC jobs, run expensive scientific campaigns, consume allocation, modify module environments, or access live licensed services without explicit authorisation. Do not run heavy computation on login nodes. Use local fixtures and non-interactive tests; report external validation that needs user execution.

## Mandatory: third-party code is read-only

**Never modify third-party code unless the user explicitly authorises changes to that specific third-party code.**

This applies to every task, including bug fixes, refactors, formatting, dependency/build fixes, generated-source changes and implementation-plan instructions.

- Treat external engines (including GPUMD, NEP, VASP and LAMMPS/MatPL), installed Python dependencies, vendored libraries, SDKs and externally authored tools as third-party regardless of their filesystem location. Establish ownership before editing.
- Do not patch, reformat, rename, move, delete or regenerate third-party source, vendor-owned metadata or generated external artifacts. Change project-owned adapters, templates, tests and integration call sites instead.
- A general request to implement an issue or fix a build is not permission to modify dependencies. If a task requires a third-party change, stop that portion and report the exact dependency/file and required change for explicit authorisation.
- Confirm zero unauthorised third-party changes in the final diff.

Do not commit generated simulation outputs, training artifacts, local project state, caches, credentials, API keys, POTCAR files or other licensed data. Follow the architecture PDD and repository hygiene checks. The former project-owned regression suite and its fixtures have been removed; no replacement suite is maintained.

## Validation and delivery

Use the repository's CI workflow (`.github/workflows/tests.yml`) and configuration as the source of truth for validation commands. For ordinary code changes, run the relevant focused tests and the full applicable CI gates, from the repository root in a compatible environment:

```sh
python -m pip install -e .
python -m compileall -q src utilities examples
ruff format --check .
ruff check .
pyright
```

There is intentionally no pytest collection or regression-suite gate. Verify the CI tracked-file hygiene check and use one-off packaging/import checks where useful. Live VASP, GPUMD, Slurm, CUDA, Materials Project or other external validation is separate and must be run only when authorised, available and appropriate. Do not claim a real-engine check passed when only local validation ran.

For each applicable validation gate, state **PASS**, **FAIL**, **NOT RUN** or **NOT APPLICABLE**, with the actual result or reason. Documentation-only changes require appropriate document/link/diff checks rather than unnecessary scientific runs. A blocked or partially validated task is not fully validated.

When finished, provide a concise summary of:

- Changes made and the issue requirements addressed.
- Files affected.
- Validation performed and actual results.
- Unresolved issues, assumptions, limitations and exact required manual or HPC checks.
