# NEPFlow Training Stage — Master Product Design Document

**Document status:** Master PDD  
**Applies to:** All future implementations of the NEPFlow potential-training stage  
**Purpose:** Define the scientific, data, optimisation, HPC orchestration, provenance, validation, and extensibility requirements for converting verified DFT results into trained and optimised machine-learned interatomic potentials.

---

## 1. Purpose

The training–validation campaign converts verified first-principles results produced by the DFT stage into scientifically accepted machine-learned interatomic potentials. Training and Validation are successive stages for each candidate; the dataset-owned TrainingCampaign coordinates them without becoming an additional top-level optimisation stage.

The campaign workflow must:

1. assemble a scientifically valid training dataset from verified DFT calculations;
2. extract and validate structures, energies, forces, and virial stresses;
3. create immutable dataset versions;
4. define one or more potential-training configurations;
5. train candidate potentials on HPC resources;
6. monitor and safely resume long-running training campaigns;
7. optimise sensitive model and loss-function hyperparameters;
8. compare candidate potentials using both fitting metrics and physically meaningful material-property targets;
9. preserve dataset-specific memory of previous hyperparameter trials;
10. identify and promote the most suitable actually trained and fully validated eligible potential or set of potentials for subsequent use in Simulation.

The defining product requirement is:

**For a fixed DFT dataset, NEPFlow should be able to autonomously search for, train, evaluate, and retain the potential configurations that best reproduce both the underlying first-principles labels and the material properties the user actually cares about.**

NEP is the initial MLIP family, but the training-stage architecture must not permanently depend on NEP-specific assumptions.

---

## 2. Product Objective

Given:

- an immutable set of verified DFT results;
- a declared training/test partition;
- an MLIP family;
- a model and hyperparameter search space;
- loss-function configuration;
- manually or programmatically defined target material properties;
- an HPC/site configuration;
- a training budget;
- a model-ranking policy;

the dataset-owned `TrainingCampaign` shall coordinate the following workflow:

1. build a validated machine-learning dataset;
2. create a stable dataset identity;
3. initialise or resume a training campaign owned by that dataset;
4. propose candidate hyperparameter configurations;
5. train multiple candidate potentials, potentially concurrently;
6. self-resubmit or recover interrupted training runs where appropriate;
7. start Validation for each candidate as soon as Training produces its verified immutable NEP artifact;
8. obtain fitting metrics against known DFT labels, measured physical properties and residuals against known references;
9. after every candidate in the batch is evaluated or terminal-failed, update the dataset-owned optimisation memory and optimiser;
10. persist further batches of hyperparameter trials before submission;
11. stop according to explicit convergence, budget or other terminal criteria;
12. promote only actually trained and fully validated eligible models, or report no acceptable NEP.

Training fits one candidate and publishes its immutable model artifact; Validation evaluates that candidate against held-out DFT labels and the declared known reference suite. The campaign owns the dataset association, trial batches, optimiser and promotion policy. A completed candidate is successfully trained and fully evaluated, not merely a run with `nep.txt` present. A `candidate_id`/`model_run_id` identifies a candidate, never the campaign. Training and Validation have separate run/attempt records.

A completed campaign must make it possible to determine exactly why a particular potential was preferred over the alternatives.

---

## 3. Design Principles

### 3.1 DFT labels are authoritative

Training data must originate only from DFT calculations that the preceding stage has marked as scientifically valid and complete.

The training stage must never invent, interpolate, repair, or silently substitute missing DFT labels.

### 3.2 Dataset identity and model identity are immutable

A trained potential is meaningful only in relation to the exact dataset and training configuration used to produce it.

Every model run must therefore reference an immutable dataset identity.

### 3.3 Hyperparameters are part of the scientific experiment

Changes to:

- radial cutoff;
- angular cutoff;
- descriptor size;
- network size;
- loss weights;
- regularisation;
- population size;
- batch size;
- optimiser settings;
- training duration;

must be recorded as explicit model configurations.

### 3.4 Training loss is not the final objective

A potential with lower fitting loss may reproduce important physical observables less accurately.

Model selection must therefore support multiple objectives, including directly calculated material properties.

### 3.5 Optimisation memory belongs primarily to the dataset

The usefulness of a hyperparameter configuration depends strongly on:

- chemistry;
- training-set size;
- structure families;
- label distribution;
- virial availability;
- target properties.

Hyperparameter experience shall therefore be attached to a dataset or a clearly defined compatible dataset family.

### 3.6 Parallel candidate training is a first-class workflow

The stage must support multiple potential candidates being trained simultaneously, subject to HPC limits.

### 3.7 Long-running optimisation must be resumable

The training controller may itself require repeated SLURM allocations.

Controller resubmission must not duplicate active training jobs or lose campaign state.

### 3.8 Physical validation and model fitting are separate evidence sources

Training/test errors quantify agreement with labelled configurations.

Material-property tests quantify whether the model reproduces relevant collective physics.

Both must remain visible independently even when combined into an optimisation score.

### 3.9 Backend independence

The stage should distinguish generic MLIP campaign orchestration from backend-specific training rules.

NEP-specific configuration and parsing belong in an MLIP backend interface.

### 3.10 Accuracy takes precedence over simulation speed

The computational performance of a trained potential in GPUMD is an important validation and reporting metric because the final model may be used for very large or long simulations.

However, simulation speed is subordinate to scientific accuracy and required physical-property fidelity.

A faster potential must not outrank or replace a more accurate potential merely because it executes GPUMD simulations more quickly when the accuracy difference is scientifically material.

Performance may be used to distinguish models only after mandatory accuracy and physical-property requirements have been satisfied, or as an explicitly lower-priority objective within a multi-objective comparison.

---

## 4. Scope

The campaign workflow includes:

- verified DFT-result ingestion;
- label extraction;
- label validation;
- unit and sign convention normalisation;
- immutable dataset creation;
- train/test dataset materialisation;
- optional training-weight metadata;
- MLIP input generation;
- hyperparameter search-space definition;
- candidate proposal;
- HPC job submission;
- concurrent model training;
- training monitoring;
- training retry/resumption;
- Training-owned fitting execution, training-result parsing and immutable model artifact storage;
- Validation-owned fitting-metric calculation against DFT labels and user-defined property benchmarking against known references;
- hyperparameter optimisation;
- dataset-owned optimisation memory;
- candidate ranking and promotion;
- training campaign reporting.

The campaign workflow does **not** include:

- generation of candidate atomic structures;
- sparse selection from the original generated population;
- DFT execution;
- Simulation: applying an accepted potential to unknown scientific quantities, including large-scale production GPUMD runs;
- active-learning acquisition of new DFT structures.

If training reveals a dataset deficiency, it may report that deficiency to workflow logic, but it must not fabricate replacement labels.

---

## 5. Inputs

The stage shall consume versioned inputs from several sources.

### 5.1 Verified DFT calculations

For every selected structure used by training or test data, the stage shall receive:

- structure identity;
- accepted DFT calculation identity;
- accepted DFT attempt/variant identity;
- atomic species;
- atomic positions;
- periodic cell;
- periodic boundary conditions;
- total energy;
- atomic forces;
- virial or stress where configured;
- relevant provenance;
- result artifact hashes.

### 5.2 Dataset partition

The stage shall receive explicit membership for:

- training structures;
- test structures;
- optional validation/property-specific subsets.

Membership must be based on stable structure identity, not transient file index.

### 5.3 MLIP backend

The training specification shall declare the model family, initially including NEP.

Future backends may include other MLIP families.

### 5.4 Hyperparameter domain

The specification shall define:

- fixed parameters;
- optimisable parameters;
- allowed ranges or categorical values;
- parameter dependencies;
- prohibited combinations;
- optional priors;
- optional initial candidates.

### 5.5 Material-property targets

Physical-property validation is opt-in and restricted to pure elements. The user supplies only reference values in a four-column CSV as specified in §36. Existing single-element project seeds provide the starting structures. Units, protocols, numerical settings, scoring policy, structure preparation and hashes are resolved internally. Held-out DFT validation remains independent and retains its full chemical-system scope.

### 5.6 HPC configuration

The training stage shall receive:

- scheduler/site configuration;
- permitted GPU/node resources;
- concurrency limits;
- training executable command;
- controller walltime;
- per-training-job walltime;
- retry limits.

Controller and child-job walltimes are distinct resource policies.  The
`slurm.walltime` setting governs the nepflow controller allocation, while
`slurm.train_nep_walltime` governs each NEP training child allocation.  Neither
setting may silently substitute for the other, and the exact worker policy is
persisted with every training attempt.

### 5.7 Optimisation budget

The user shall be able to define limits such as:

- maximum number of trained candidates;
- maximum concurrent candidates;
- maximum GPU-hours;
- maximum wallclock campaign time;
- maximum failed trials;
- maximum optimisation rounds.

---

## 6. Output Contract

The campaign shall produce:

1. an immutable dataset;
2. a dataset manifest;
3. a training campaign record;
4. separate Training and Validation run/attempt records, immutable trained artifacts, and zero or more fully evaluated candidate-potential records;
5. complete failed-trial history and batch terminal records;
6. fitting metrics for every fully evaluated candidate;
7. measured physical-property vectors, reference residuals and gate outcomes for every fully evaluated candidate where configured;
8. dataset-owned hyperparameter memory;
9. model-ranking results;
10. zero or more scientifically eligible promoted potential artifacts, with an explicit no-acceptable-NEP outcome if none qualifies;
11. a reproducibility and campaign report.

Simulation shall consume an accepted model identity, not merely a “latest” file. Standalone Validation may independently evaluate an explicit model identity against an explicit reference suite.

---

## 7. Dataset Identity

Every training dataset shall have a stable **dataset_id**.

The dataset identity shall depend on:

- ordered training structure identities;
- ordered test structure identities;
- accepted DFT calculation identities;
- accepted result artifact hashes;
- label fields included;
- unit/sign conventions;
- weighting metadata;
- dataset schema version.

Changing any scientific label or membership shall create a new dataset identity.

### 7.1 Dataset immutability

Once a dataset is finalised, its contents shall not be modified in place.

Adding or removing a structure creates a new dataset version.

Correcting an erroneous DFT result creates a new dataset version.

### 7.2 Dataset lineage

A dataset may record a parent dataset.

This is useful when a later workflow adds additional DFT structures during active learning.

---

## 8. DFT Result Extraction

The stage shall extract the quantities required by the selected MLIP backend.

For NEP-style force-field training, the canonical label set is:

- structure geometry;
- total energy;
- per-atom forces;
- virial tensor where available and configured.

### 8.1 Extraction source

Labels must be extracted from verified DFT result artifacts or a trusted parsed representation produced by the DFT stage.

### 8.2 No fallback labels

If an expected value cannot be extracted, the structure must not silently receive:

- zero forces;
- placeholder energy;
- copied values;
- approximate surrogate labels.

It must instead be:

- rejected from dataset assembly;
- quarantined for review;
- or cause dataset assembly to fail according to policy.

### 8.3 Structure-label consistency

The extracted label must be verified to correspond to the expected structure.

The stage shall detect, where possible:

- atom-count mismatch;
- species mismatch;
- order mismatch;
- cell mismatch;
- unexpected geometry replacement.

---

## 9. Units and Conventions

The dataset manifest shall define canonical units.

Recommended conventions include:

- energy: eV;
- force: eV/Å;
- cell/position: Å;
- virial: eV.

### 9.1 Virial and stress convention

Virial/stress sign and tensor ordering must be explicit.

The stage must document:

- source convention;
- conversion formula;
- output convention;
- tensor layout.

A sign mistake in virial labels can systematically damage elastic and pressure behaviour, so this conversion must be tested independently.

### 9.2 Tensor representation

The dataset schema shall define whether virial/stress is stored as:

- full 3×3 tensor;
- symmetric six-component form;
- backend-specific ordering.

Conversion to a backend-specific representation must be deterministic.

---

## 10. Label Validation

Before a structure enters an immutable dataset, validate:

- finite total energy;
- finite positions;
- finite forces;
- force array matches atom count;
- valid cell;
- valid species;
- virial shape if present;
- finite virial values if present;
- required properties are available;
- structure identity matches the expected source.

Optional sanity checks may flag:

- extreme energy per atom;
- extreme force magnitude;
- extreme virial magnitude.

These may generate warnings or rejection depending on dataset policy.

The training stage must not classify a label as unphysical solely because it is high-energy if the structure deliberately belongs to a boundary regime.

---

## 11. Missing and Partial Labels

The dataset specification shall define which labels are mandatory.

Examples:

- energy + forces required;
- virial optional;
- virial required only for designated structures;
- mixed label availability allowed by a backend.

If a backend cannot correctly train on missing label types, partial-label structures must not be included.

The final manifest shall report:

- requested structures;
- successfully extracted structures;
- excluded structures;
- exclusion reasons;
- structures with/without virial.

---

## 12. Training and Test Partitions

The training stage shall preserve the partitioning chosen upstream.

It shall not move structures between train and test sets merely to make training succeed.

### 12.1 Test labels

The test set may contain the same label types as the training set but must not contribute gradients to training unless a specific cross-validation mode declares otherwise.

### 12.2 Leakage prevention

Before finalisation, confirm that:

- no physical structure identity exists in both train and test;
- configured near-duplicate leakage checks pass;
- parent/trajectory grouping constraints are respected where applicable.

---

## 13. Dataset Weighting

The stage shall support optional label or structure weighting.

Possible weighting dimensions include:

- energy;
- force;
- virial;
- element;
- composition;
- structure family;
- perturbation family;
- data-source confidence.

Weights must be explicit and stored in the dataset/training manifest.

Dataset weighting and MLIP loss-function weighting are distinct concepts and should not be conflated.

---

## 14. Dataset Statistics

Before training begins, NEPFlow shall calculate dataset summaries including:

- train/test counts;
- atom-count distribution;
- element frequencies;
- composition distribution;
- structure-family distribution;
- energy-per-atom distribution;
- force distribution;
- virial/stress distribution;
- fraction containing virial;
- any configured weights.

These statistics help diagnose imbalance before expensive training begins.

---

## 15. Dataset-Owned Training Memory

Every immutable dataset shall own an optimisation memory.

This memory records all model-training experiments performed against that dataset.

A trial record shall include:

- trial_id;
- dataset_id;
- backend;
- hyperparameters;
- random seed;
- training resource configuration;
- outcome;
- training metrics;
- test metrics;
- property metrics;
- runtime;
- GPU-hours;
- model artifact identity;
- failure reason where applicable;
- overall objective values.

### 15.1 Memory purpose

Dataset-owned memory shall support:

- avoiding duplicate hyperparameter trials;
- identifying promising regions;
- warm-starting later optimisation campaigns;
- comparing training strategies;
- reproducible model ranking.

### 15.2 Memory immutability

Completed trial records should be append-only.

A corrected metric should produce a versioned update or derived record rather than silently overwriting historical evidence.

---

## 16. Transferable Hyperparameter Priors

Although optimisation memory belongs primarily to a dataset, NEPFlow may optionally support broader priors learned from related datasets.

Compatibility may consider:

- element set;
- number of elements;
- dataset size;
- composition coverage;
- structure families;
- label types;
- MLIP backend.

Transferred information must be identified as a **prior**, not treated as direct evidence that a configuration will be optimal for the new dataset.

The new dataset's own trial results remain authoritative.

---

## 17. Training Campaign

A **training campaign** is the complete optimisation process for a dataset under a declared objective and budget.

Each campaign shall have:

- campaign_id;
- dataset_id;
- backend;
- immutable search-space definition and search_space_id;
- objective definition and objective_id;
- material-property target set and target_set_id;
- resource budget;
- start/end state;
- immutable round/batch proposals and candidate trial list;
- promoted model identities.

The normative lifecycle is:

```text
campaign(dataset_id, target_set_id, objective_id, search_space_id)
  round N proposes immutable candidate vectors x_1 ... x_B
    candidate i: train(model_run_id) → verified model artifact
                 → validate(model_run_id, target_set_id)
                 → property vector p_i + fitting metrics + residuals
    validation may begin as soon as that candidate finishes training
  barrier: every candidate is evaluated OR terminal-failed
  fit/update optimiser using only verified eligible observations
  persist proposed next round BEFORE submitting new workers
  repeat until explicit convergence/budget/stop
  promote the best ACTUALLY trained and validated eligible model
```

The optimisation barrier is batch-synchronous; jobs within a batch are asynchronous. Terminal execution failures, cancellations and pruning are recorded and count toward the declared budget; they never supply fictitious property vectors. A measured value outside a hard acceptance limit is a valid observation with a failed scientific gate, not a failed Slurm job; exceeding the scoring tolerance alone does not fail a hard gate. Observation eligibility (verified, comparable evidence) is distinct from promotion eligibility (mandatory gates passed).

Implementation ownership: [#213](https://github.com/rk-8194/nepflow/issues/213) defines the engine-neutral library, [#214](https://github.com/rk-8194/nepflow/issues/214) the tracked executor, [#215](https://github.com/rk-8194/nepflow/issues/215) reusable GPUMD validation, and #216–#220 the initial physical validation suite. Issues #221–#226 were closed as not planned; their campaign requirements remain future design, not implementation commitments. §§36–38 supersede the original user-authored JSON input.

Multiple campaigns may be run against the same immutable dataset.

For example, one campaign may prioritise force accuracy while another prioritises elastic properties.

---

## 18. Candidate Potential Identity

Every candidate model run shall have a stable **model_run_id** derived from:

- dataset_id;
- backend identity/version;
- full effective model configuration;
- full effective training configuration;
- random seed;
- relevant backend training mode.

HPC resource choices should normally not alter model_run_id if they do not alter the training trajectory.

If backend determinism depends on GPU layout or execution mode, those factors must be included.

The campaign identity is separate from candidate/model-run identity. Each candidate links an immutable training artifact to a distinct validation-run identity for its model_run_id and target_set_id. Training attempts and Validation attempts remain separate histories.

---

## 19. Hyperparameter Categories

The system shall distinguish several classes of hyperparameter. The candidate vector `x_i` is the NEP hyperparameter descriptor derived from effective scientific model/training settings and seed, not NEP's local atomic environment descriptor. Its encoding, parameter ordering and conditional representation shall be recorded.

### 19.1 Representation/model hyperparameters

For NEP and analogous MLIPs, these may include:

- radial cutoff;
- angular cutoff;
- descriptor orders;
- radial basis size;
- angular basis size;
- maximum angular momentum/order;
- hidden-neuron count;
- model complexity controls;
- ZBL or short-range-repulsion settings;
- charge/electrostatic mode where applicable.

### 19.2 Loss hyperparameters

These may include:

- energy loss weight;
- force loss weight;
- virial loss weight;
- shear-specific weight;
- regularisation terms;
- element/species weighting.

### 19.3 Optimisation/training hyperparameters

These may include:

- population size;
- batch size;
- generation count;
- optimiser configuration;
- learning schedule where applicable;
- stopping rules.

### 19.4 Runtime hyperparameters

These affect execution rather than the scientific model, such as:

- GPU count;
- CPU threads;
- scheduler walltime.

Runtime hyperparameters belong to execution optimisation and are excluded from `x_i` unless they affect scientific training identity (for example, a determinism-relevant execution mode).

---

## 20. Hyperparameter Search Space

The campaign specification shall allow parameters to be:

- fixed;
- categorical;
- integer range;
- continuous range;
- logarithmic range;
- conditional.

Examples of conditional relationships:

- angular parameters only valid when angular descriptors are enabled;
- charge-model parameters only valid in charge mode;
- virial-loss weight meaningful only when virial labels exist.

Invalid combinations must be rejected before training submission.

---

## 21. Search Strategy

The PDD does not mandate one hyperparameter optimiser.

Future implementations may support:

- grid search;
- random search;
- Latin hypercube sampling;
- Bayesian optimisation;
- Gaussian-process methods;
- tree-structured Parzen estimation;
- evolutionary optimisation;
- successive halving;
- Hyperband-like resource allocation;
- multi-fidelity optimisation;
- custom domain-specific heuristics.

The optimiser must consume the same trial/result contract regardless of strategy. At each batch-wide optimisation barrier, fit/update an inspectable response mapping `f(x) → p` with uncertainty using verified eligible observations, where `p` is the actual measured physical-property vector (§38). Acquire new vectors by balancing predicted normalised residual reduction, exploration and batch diversity. Record the acquisition policy, uncertainty and proposals; surrogate predictions are never measured results. Optimiser choice remains replaceable.

---

## 22. Initial Trial Design

A new dataset with no optimisation memory should begin with a deliberately informative initial design rather than arbitrary settings.

The campaign may include:

- a baseline/default configuration;
- low/high cutoff candidates;
- balanced loss-weight configurations;
- model-complexity variants;
- prior-informed candidates.

The initial set should provide enough variation for later optimisation to infer useful trends.

---

## 23. Multi-Fidelity Training

Full training of every poor candidate may be wasteful.

The stage should support optional multi-fidelity strategies.

Candidate models may first be trained using:

- fewer generations;
- smaller optimisation budget;
- reduced repeat count;
- other backend-supported early fidelity.

Promising candidates can then be promoted to full training.

### 23.1 Fidelity provenance

Partial and full trials must remain distinct records.

A low-fidelity score must not be treated as directly equivalent to a fully converged model.

### 23.2 Promotion policy

Promotion to higher fidelity should consider:

- fitting metrics;
- learning trajectory;
- physical-property metrics available at that fidelity;
- diversity of retained candidates.

---

## 24. Multiple Random Initialisations

Training algorithms may have stochastic variation.

The stage shall support training multiple replicates of the same hyperparameter configuration with different random seeds.

This allows estimation of:

- mean performance;
- variance;
- robustness;
- failure probability.

A configuration should not necessarily be preferred because of one unusually favourable random run.

The campaign specification should define when replicate training is required.

---

## 25. HPC Self-Submission

Training and Validation workers shall be submitted autonomously through the existing scheduler boundary; `Scheduler`/`SlurmScheduler` are the sole Slurm authority. The persistent campaign launcher coordinates separate NEP training workers and tracked scientific validation jobs, not an independent scheduler.

The stage shall support:

- pending trial queue;
- concurrency limits;
- job priorities;
- resource allocation;
- scheduler job tracking;
- job cancellation;
- retry/resume.

Training campaigns may have many candidate models active simultaneously.

---

## 26. Concurrent Potential Training

Parallel training is a first-class feature.

The controller shall support:

- configurable maximum concurrent training jobs;
- global GPU/node limits;
- per-campaign limits;
- fair allocation across candidate configurations;
- preservation of optimiser state while jobs are in flight.

Jobs within the persisted batch complete asynchronously. Validation of candidate A may overlap Training of candidate B and starts as soon as A has a verified model artifact and resources permit. Pending jobs in the same batch may be dispatched subject to concurrency limits, but the optimiser must not update or propose the next batch until every candidate in the current batch is evaluated or terminal-failed.

---

## 27. Training Controller Self-Resubmission

The campaign controller itself may run under finite SLURM walltime.

The controller launcher shall remain in its allocation and repeatedly
reconcile the persisted campaign until the campaign is terminal or the
allocation reaches its resubmission deadline.  A single launcher invocation is
therefore not a one-pass training contract.

Before its allocation expires, it shall:

- persist campaign state;
- persist optimiser state;
- persist all known scheduler job IDs;
- preserve pending proposals;
- exit with an explicit resubmission condition.

Each NEP training candidate runs as a separate scheduler worker submitted
through the scheduler boundary.  The controller must never execute NEP
directly in the launcher process.  While a worker remains pending or running,
the controller polls it using the configured interval and retains its durable
job ID across launcher turnover.

A new controller allocation shall:

- reconcile existing Training and Validation jobs using their persisted job IDs;
- detect completed jobs;
- detect failed jobs;
- avoid duplicate submission;
- resume optimisation.

Controller resubmission must be idempotent.

On restart, persisted active Training and Validation attempts are reconciled using their existing
worker job IDs before any new candidate is submitted. The batch proposal and barrier state are restored from `StateStore`.  Reconciliation must not
cancel or duplicate that worker when the controller reaches its deadline;
`SelfResubmitExit` is propagated to the workflow boundary so the outer CLI
can resubmit the controller allocation.

---

## 28. Training Job State Model

Recommended trial states include:

- `proposed`
- `prepared`
- `pending`
- `submitted`
- `queued`
- `running`
- `completed_pending_evaluation`
- `evaluating`
- `completed`
- `retryable_failed`
- `permanently_failed`
- `cancelled`
- `pruned`

These are candidate lifecycle projections, not a substitute for distinct Training and Validation run/attempt records. `completed_pending_evaluation` means a verified training artifact exists; `completed` means required Validation evidence is fully collected and verified, whether or not its scientific gates passed. Only `completed` or explicit terminal failure/cancellation/pruning can satisfy the batch-wide optimisation barrier. The campaign state is derived from the collective trial state.

---

## 29. Training Attempts

A model trial may require more than one execution attempt in either Training or Validation. Each attempt belongs to its own run identity and is recorded in `StateStore`.

Each attempt shall record:

- scheduler job ID;
- resources;
- start/end timestamps;
- exit state;
- training progress reached;
- checkpoint artifacts;
- failure reason;
- retry decision.

Attempt history must not be overwritten.

---

## 30. Training Failure Taxonomy

At minimum, distinguish:

### 30.1 Scheduler/HPC failures

- node failure;
- GPU failure;
- preemption;
- walltime;
- OOM;
- launch failure;
- filesystem error.

### 30.2 Backend/runtime failures

- CUDA error;
- numerical overflow/NaN;
- segmentation fault;
- invalid input;
- unsupported parameter combination;
- corrupted checkpoint;
- training executable failure.

### 30.3 Optimisation failures

- divergent loss;
- loss becomes NaN/Inf;
- training stalls;
- backend fails to produce a valid model;
- candidate violates a post-training validity rule.

### 30.4 Evaluation failures

- model cannot be loaded;
- property validation fails to execute;
- output metrics cannot be parsed.

Failure classification must occur before retry policy is applied.

---

## 31. Self-Healing and Retry

The stage shall apply controlled recovery policies.

### 31.1 Resource-only recovery

Possible actions:

- increase walltime;
- increase memory;
- change GPU allocation;
- resubmit after node failure;
- clean transient scheduler state.

### 31.2 Resume from checkpoint

Where supported by the backend, a failed or interrupted training run should resume from a verified checkpoint rather than restart from generation zero.

Checkpoint reuse must preserve model_run identity only if the mathematical training process remains equivalent.

For GPUMD NEP training, NEPFlow owns the cumulative scientific generation
target.  The generation value in a resumed `nep.in` and the generation rows in
`loss.out` are local to that scheduler segment; `nep.restart` carries optimiser
state but does not carry the global generation count.  A checkpoint advances
durable cumulative progress only after `nep.restart`, `nep.txt`, and local
progress have been verified together.  Every resumed worker receives only the
remaining generation budget.  The canonical model identity remains based on
the full configured target, not on how many scheduler segments were needed.

### 31.3 Invalid hyperparameter trial

A trial that consistently fails because of its parameter configuration should be marked invalid/permanently failed.

The optimiser must learn that the configuration or region is undesirable rather than endlessly resubmit it.

### 31.4 Retry limits

Configure:

- maximum attempts per model trial;
- maximum retries by failure class;
- global failed-trial budget.

---

## 32. Training Progress Monitoring

Where available, the stage should extract:

- current training generation/epoch;
- target generation/epoch;
- total loss;
- energy loss;
- force loss;
- virial loss;
- regularisation loss;
- elapsed time;
- estimated remaining time.

For the GPUMD NEP backend, progress must distinguish segment-local generation
from cumulative observed and committed generation.  A local counter reset on
restart is not evidence that cumulative training restarted, and provisional
active progress must not be committed until a verified checkpoint or a
successful final worker completion is persisted.

Progress metrics should be persisted as time series where practical.

They are useful for:

- early pruning;
- failure detection;
- learning-curve diagnostics;
- runtime prediction.

---

## 33. Early Stopping and Pruning

The campaign may stop poor trials before full completion.

Pruning policies may consider:

- persistently poor test loss;
- divergent loss;
- no improvement over a configured interval;
- strong domination by existing candidates;
- estimated inability to meet property objectives;
- budget pressure.

Pruned trials must remain in optimisation memory.

The optimiser should distinguish a deliberately pruned trial from an execution failure.

---

## 34. Training Metrics

Validation shall evaluate every successfully trained candidate using a standard fitting-metric set against authoritative DFT labels, separately from physical-property residuals.

At minimum where applicable:

- energy MAE;
- energy RMSE;
- energy error per atom;
- force-component MAE;
- force-component RMSE;
- force-magnitude error;
- virial/stress MAE;
- virial/stress RMSE.

Metrics should be reported separately for:

- training set;
- test set.

### 34.1 Stratified metrics

Where sample counts permit, report metrics by:

- element;
- composition range;
- structure family;
- perturbation family;
- defect type;
- energy regime;
- force regime.

A single global RMSE may hide serious deficiencies.

---

## 35. Overfitting Diagnostics

The stage shall evaluate evidence of overfitting.

Possible signals include:

- large train/test error gap;
- decreasing train loss with stagnant or worsening test loss;
- highly unstable property metrics;
- strong sensitivity to random seed.

Overfitting diagnostics should influence model ranking but remain visible separately.

---

## 36. Material-Property Reference Library

### 36.1 User-facing contract

The sole required physical-property input is a project-owned CSV (conventional filename `validation_targets.csv`) referenced by validation configuration. Each data row contains exactly four fields: `element,phase,property,value`. Example headerless file:

```csv
W,bcc,C11,531
W,bcc,C12,192
W,bcc,C44,163
W,bcc,Tm,3695
Ti,hcp,C11,176
Ti,hcp,C33,190
```

These values illustrate syntax, not prescribed reference data. Use canonical property identifiers (e.g. C11, not 11); units and reference conditions are defined internally. Require finite numerical values and unique (element, phase, property) keys. Reject invalid elements, duplicates, unsupported property/phase combinations and missing or ambiguous matching seeds before submission. No target file means no physical-property jobs; held-out DFT validation is unaffected. A single row or any partial property set is valid.

Physical-property campaigns are **pure-element only**. Do not accept alloy compositions, binary/ternary/higher-order systems, compounds or mixed-species seeds as physical targets. This does not restrict Generation, the chemistry of a trained potential, held-out DFT energy/force/virial validation or Simulation.

### 36.2 Seed selection and sparse execution

Resolve only explicitly requested (element, phase) groups against existing single-element project seeds with matching declared prototype identity, e.g. bcc, fcc, hcp. The seeds are the authoritative geometry source. Never infer the phase from the element, hardcode elemental ground-state structures, silently fetch an external replacement or require a separately authored validation structure. Multiple matches must be resolved by an unambiguous existing project seed identity/selection policy; otherwise fail explicitly.

Unlisted element/phase pairs must not trigger validation jobs merely because seeds exist. Unlisted properties are not required measurements, scored targets or gate failures. No complete lattice or elastic target family is required. Run necessary internal prerequisites even if their properties are unlisted, e.g. equilibrium relaxation before C11. A native job may emit a full tensor or cell; retain these as evidence, not additional targets.

### 36.3 Internal resolved records

Resolve the CSV into typed immutable internal records containing property identity, pure-element composition, phase, selected seed identity/hash, registered property definition/version, canonical unit, reference conditions, supplied reference value, CSV provenance, scientific protocol identity/hash and effective scoring policy. Generate required structures and hashes automatically. The user does not author expanded JSON records, structure files, SHA-256 digests, backend keys, simulation parameters, tolerances, family weights or hard limits.

Versioned internal property definitions and validation policy provide complete defaults for supported targets, including finite positive absolute scoring tolerances, family assignment, nonnegative target/family weights and optional independent hard limits. Document the numerical policy and any separately supported optional overrides; no mandatory second configuration file. Do not invent material-specific reference values. Preserve §§39–43 scoring and gate semantics. The reference value is not a simulation control.

Bind the canonical resolved targets, seed identities, protocol definitions and effective policy to target_set_id and campaign identity. Bind candidate-dependent structures and hashes to scientific job/validation identities. Never reuse model-dependent preparation across different candidates. Changes create new appropriate identities; reuse evidence only after explicit compatibility verification.

### 36.4 Supported properties

Initial scope: lattice parameters a, b, c (as applicable, Å); phase-appropriate elastic stiffnesses Cij (GPa); melting temperature Tm (K). The internal registry determines admissible phase/property combinations, units, fixed conditions and protocols. Extend cubic-only stiffness support to supported noncubic phases (§51). Future pure-element properties may include cohesive energy, elastic moduli, defect formation energies, surface energy, thermal expansion and phonon-derived quantities once their protocols are verified. Compound formation enthalpy and alloy-specific properties are outside this target contract. Do not expose unsupported identifiers as implemented.

---

## 37. Property Calculation Protocols

The user specifies what to reproduce, not how to measure it. Resolve the requested property to a versioned internal scientific protocol. Fixed job files and numerical settings are literal library resources copied and hashed unchanged. A scientific driver may calculate concrete commands when its algorithm requires dynamic conditions. No user target-driven substitution into fixed job files.

### 37.1 Lattice and equilibrium preparation

Use existing geometry-aware generation and replication helpers to construct conventional cells and suitable supercells from the selected project seed, preserving phase, pure composition, cell mapping and provenance. Choose dimensions compatible with the candidate cutoff and scientific protocol. The seed provides initial geometry, not the reference value. Relax with the candidate at registered conditions, including independently relaxing necessary noncubic lattice dimensions; hydrostatic-only relaxation is insufficient for general noncubic parameters. Do not require a lattice reference to prepare a cell or perform elasticity.

### 37.2 Elastic constants

Reuse the same candidate's verified relaxed equilibrium structure. One native full tensor calculation supplies requested components for the element/phase group. Apply the phase-appropriate symmetry and canonical Voigt convention. No cubic averaging for noncubic phases and no unlisted stiffness targets.

### 37.3 Melting temperature

Automatically prepare and equilibrate solid and liquid reference configurations and a two-phase coexistence structure using the selected pure-element seed and candidate potential. The versioned melting procedure owns physical search interval determination, phase calibration, simulation controls and bounded trial search. The user supplies only Tm, never solid/liquid snapshots, a coexistence cell, structure hashes or bracket. Establish a genuine bracket from observed growth, not the reference value. Fail or return undetermined if preparation or bracketing cannot be established. Retain model-specific generated inputs, hashes, seeds and trial evidence; use the existing tracked executor, not a separate scheduler.

### 37.4 Other properties

Add pure-element property identifiers only with a verified internal protocol, canonical units and reference conditions. Compound and alloy calculations belong to separate scientific workflows.

---

## 38. Property Evaluation Engine

For each candidate with a verified trained model artifact, Validation shall launch the required property-evaluation jobs without waiting for the other candidates in the batch.

These may use:

- GPUMD;
- ASE with the candidate potential;
- another backend-specific evaluation engine.

Property evaluation jobs shall use the engine-neutral `job_library` and tracked shared scientific-job executor under the existing `Scheduler`/`SlurmScheduler` and `StateStore` contracts. Literal fixed scientific-input files and versioned checkpoint-capable Python drivers share the same execution lifecycle; backend adapters own commands and scientific output interpretation. No library definition or driver may implement its own scheduler or submit untracked child Slurm jobs. The same library job may later be requested by Simulation, which calculates unknown quantities rather than comparing known targets.

Jobs may run concurrently across candidate models and requested properties. Schedule only listed element/phase groups and properties plus necessary prerequisites, sharing compatible jobs within a candidate. The measured property vector `p_i` contains actual engine-derived quantities (e.g. a0, C11, C12, C44, Tm) with units, phase/composition, conditions, protocol identity/version and provenance. Surrogate predictions are not measured results. Missing or failed calculations remain explicit failures, not fabricated values.

---

## 39. Property Metric Normalisation

Each target j has an observed value p_j, reference p_ref,j and a finite positive absolute scoring tolerance tau_j, all in the same declared canonical unit. Define:

`e_j = p_j - p_ref,j`

`r_j = e_j / tau_j`

`within_tolerance_j = abs(r_j) <= 1`

Preserve the signed residual for response analysis. The dimensionless squared residual is the ranking penalty before weighting. A tolerance is an application-specific accuracy scale, not automatically a hard acceptance limit. Reference/measurement uncertainties shall be recorded separately and handled by a declared acceptance policy, never silently substituted for tau_j.

M1 uses absolute tolerances in canonical units. Resolve the tolerance automatically from versioned internal policy. A percentage-based policy for a nonzero reference must explicitly convert to the canonical unit (e.g. 0.5% of 3.2 Å = 0.016 Å); store the resolved absolute value, not an extra CSV column. Do not use relative error for near-zero or sign-changing quantities, or silently guess the scale. Alternative normalisation policies in future must be explicitly versioned and validated.

---

## 40. Hard Property Gates

A mandatory numeric target has an independent maximum permissible absolute error g_j (finite, positive, in the same unit, and >= tau_j in M1). Its gate passes iff abs(e_j) <= g_j, including the boundary. A soft-only target has no mandatory numeric limit (g_j=null). A weight of zero never disables a mandatory gate. Keep the tolerance flag and gate outcome separate; exceeding the scoring tolerance but remaining within the hard limit is a valid, eligible measurement if all other gates pass.

Examples of additional hard gates, when supported by an explicit validated protocol, include correct phase ordering or physical stability within supported pure-element protocols. Hard gates cannot be compensated by any other property's accuracy, aggregate score, performance or a surrogate prediction. Missing, invalid or indeterminate required evidence cannot pass. Scientific gate failure is a measured result, not an execution failure.

---

## 41. Soft Property Objectives and Family Weights

All configured targets, including mandatory ones, may contribute to ranking via an explicit nonnegative importance weight w_j; hard-gate eligibility is independent of ranking. The versioned internal policy defines the tolerance and weight for property-specific accuracy and scientific importance; neither is required in the CSV. They are independent of the training loss coefficients lambda_E/F/V and the hard limit g_j.

Targets belong to explicitly named property families (e.g. lattice, elasticity, melting). Each family f has a finite nonnegative importance weight W_f. A positive-weight family must have at least one positive-weight target. Reject missing/unknown family identifiers, orphan family weights, nonfinite/negative weights or ambiguous policy. Zero-weight families and zero-weight targets do not contribute to the scalar objective but still require their configured measurements and hard gates. A campaign must have at least one active scientific objective (physical or held-out DFT).

Family weighting prevents the number of requested phases or tensor components from silently deciding the relative importance of properties. Unrequested quantities never enter the denominator.

---

## 42. Multi-Objective Model Optimisation

Model quality includes physical properties, held-out DFT energy/force/virial accuracy, stability and computational performance. GPUMD performance is subordinate to scientific accuracy and may only break comparable accuracy ties under the declared policy. The optimiser remains replaceable; future Pareto strategies are permitted but must obey the same independent scientific gates.

### 42.1 M1 weighted scalar objective

For each positive-weight family f, define its loss as the weighted mean of squared normalised residuals over its targets:

`L_f = sum_{j in f}(w_j * r_j**2) / sum_{j in f}(w_j)`

The normalised physical-property loss is:

`L_phys = sum_f(W_f * L_f) / sum_f(W_f)`

where both family sums include positive-weight families only. If no physical family is active, the physical contribution is explicitly disabled (zero contribution, not a missing measurement fallback); the campaign must have a positive-weight held-out DFT objective.

The M1 combined accuracy objective is:

`J = property_weight_multiplier * L_phys + sum_m(weight_m * (metric_m / scale_m)**2)`

The second term is the existing separate held-out DFT metric group with explicitly configured scales, weights and independent static gate maxima. A zero physical multiplier disables the physical ranking contribution but never its required observations or gates. Reject a campaign with no effective positive objective weight.

Record the formula/version, full coefficient policy and per-target effective contributions (including both family normalisations and physical multiplier), per-family losses and contributions, physical loss, separate static terms and total. For a disabled contribution record its explicit status; missing/invalid measurements must not be replaced by zero. Both measured scoring and acquisition over predicted physical-property draws shall use exactly the same loss and gate policy through one shared pure evaluator (not duplicated arithmetic); predicted values never become measured observations. GPUMD runtime and complexity do not enter M1 accuracy loss.

### 42.2 Future Pareto optimisation

A future version may preserve multiple measured candidates with different strengths, subject to mandatory gates and explicit promotion policy. It must not silently replace the declared M1 scalar objective.

---

## 43. Example and acceptance invariants

For illustrative equal-weight single-target lattice and elasticity families, a 10% lattice-parameter error with a 0.5% scoring tolerance gives r²=400; a 10% elastic-constant error with a 10% scoring tolerance gives r²=1. Their relative penalty is 400:1. With equal family weights the physical loss is (400+1)/2=200.5. If the lattice hard limit is 1%, that candidate is ineligible irrespective of its total score. These percentages are illustrative, not universally approved defaults; the internally resolved policy stores corresponding absolute values.

Within any family, adding identically distributed comparison points with the same average weighted squared residual must not increase that family's influence. Doubling all within-family weights or all active family weights leaves the normalised physical loss unchanged. Changing relative importance changes ranking but never independent gate outcomes. A measured candidate beyond tau but within g remains eligible if all other mandatory gates pass. A complete gate-failed candidate retains a finite measured score for learning; a partial/invalid suite has no comparable score. The campaign selects the best actually measured eligible vector, not a predicted global optimum.

---

## 44. Hyperparameter Sensitivity Analysis

The campaign should be able to report how model behaviour changes with hyperparameters.

Useful analyses include:

- performance versus radial cutoff;
- performance versus angular cutoff;
- energy/force/virial trade-offs as loss weights change;
- model complexity versus test error;
- property error versus model size;
- training cost versus accuracy.

Report the inspectable descriptor-to-measured-property mapping `f(x) → p`, its uncertainty and measured residuals alongside sensitivity results. This converts optimisation memory into scientific insight rather than merely producing one winning configuration.

---

## 45. Dataset-Specific Parameter Memory

After a campaign, the dataset shall retain:

- best-known parameter sets;
- Pareto-optimal parameter sets;
- failed parameter regions;
- sensitivity summaries;
- trial history;
- property responses.

A future campaign on the same dataset should start from this evidence rather than from scratch.

### 45.1 Compatible dataset evolution

If a new dataset is a direct extension of an earlier dataset, prior memory may be imported as a warm-start prior.

The new campaign must still reevaluate candidate configurations because the optimum may move as the dataset changes.

---

## 46. Candidate Model Artifact Contract

A valid immutable trained artifact record shall include its training provenance; linked Validation records supply test/property evidence. The combined candidate record shall include:

- model_run_id;
- dataset_id;
- backend;
- exact effective training input;
- hyperparameters;
- random seed;
- model artifact(s);
- artifact hashes;
- training metrics;
- test metrics;
- property metrics;
- training runtime;
- resource use;
- backend version;
- completion status.

No model should be identified only by a folder name such as “latest”.

---

## 47. Model Promotion

A completed candidate is not automatically an accepted potential.

Promotion requires a policy and is owned by the campaign after the batch-wide optimisation barrier. Only actually trained and fully validated candidates that pass every mandatory gate may be accepted; a predicted optimum must first be trained and validated.

The policy may require:

- all mandatory fitting metrics available;
- no hard property-gate failures;
- no numerical/model-load failure;
- acceptable test error;
- acceptable virial accuracy where relevant;
- acceptable property score;
- optional stability checks;
- reported GPUMD simulation performance;
- acceptable computational cost.

Accuracy and physical-property requirements shall be evaluated before GPUMD runtime is used as a preference. Among candidates that satisfy the required scientific gates, simulation performance may be used as a secondary discriminator.

### 47.1 Single-winner promotion

The campaign may promote one preferred model.

### 47.2 Multi-model promotion

The campaign may instead promote several fully validated eligible models.

This is useful when:

- multiple Pareto-optimal candidates exist;
- differences are within uncertainty;
- optional further independent validation may distinguish them.

Such optional Validation may be requested explicitly without automatically restarting the campaign; it does not replace required candidate Validation.

---

## 48. Model Ranking

Ranking must be reproducible and explainable.

For every promoted model, the report shall state:

- objective values;
- hard-gate results;
- fitting metrics;
- property metrics;
- GPUMD simulation runtime/throughput metrics;
- resource cost;
- comparison to other finalists.

The system must never report “best model” without recording the criteria that produced that result.

---

## 49. Physical Stability Screening

Before expensive property calculations, candidate Validation may optionally perform low-cost sanity screens.

Examples:

- model loads successfully;
- finite energy/forces for known structures;
- short static relaxation does not catastrophically diverge;
- obvious lattice collapse does not occur;
- reference phase energies are finite.

These are screening tests, not replacements for the remaining required candidate Validation.

---

## 50. Formation-Enthalpy Evaluation

Compound formation enthalpy and alloy mixing enthalpy are outside physical-property campaign targets. Separate future scientific workflows may evaluate them using defined elemental/phase reference states, normalization, thermodynamic conditions and relaxation protocols. Multicomponent held-out DFT validation remains supported.

---

## 51. Elastic-Constant Evaluation

The CSV specifies only the requested elastic constants for a pure-element seed phase. Equilibrium preparation, strain convention, amplitudes, relaxation and native tensor interpretation belong to the internal protocol. Reuse the candidate's relaxed structure and one full tensor per compatible element/phase group. No explicit lattice target is required.

Cubic symmetry (bcc/fcc) has independent C11, C12, C44. Hexagonal symmetry (hcp) has independent C11, C12, C13, C33, C44; C66 is related to (C11 − C12)/2. Support phase-appropriate independent components, canonical Voigt ordering and appropriate symmetry/geometry checks. Extend other symmetries only with verified protocols. Preserve the raw tensor and compare only requested components. A partial target set is valid.

---

## 52. Lattice-Constant Evaluation

Generate a model-compatible simulation cell internally from the matching project seed and relax using registered conditions. The user supplies only requested lattice quantities and reference values. Noncubic phases require appropriate independent cell relaxation. Retain all geometry for downstream jobs but score only requested axes; no complete lattice target set is required.

---

## 53. Training Cost Accounting

Every trial should record resource cost.

Possible measures include:

- GPU-hours;
- node-hours;
- walltime;
- energy consumption where available;
- model evaluation speed.

The optimiser may include cost as an objective or constraint.

A modest accuracy improvement may not justify a substantially more expensive model, depending on project goals.

---

## 54. Model Complexity and GPUMD Simulation Performance

The stage should track model complexity and actual GPUMD execution performance because the final potential may be used in simulations containing millions of atoms over long trajectories.

Relevant measures may include:

- parameter count;
- descriptor complexity;
- cutoff radius;
- wall-clock time for a standard GPUMD benchmark;
- atom-steps per second;
- ns/day where meaningful for the benchmark;
- GPU utilisation;
- memory usage.

### 54.1 Standardised GPUMD benchmark

Runtime comparisons between candidate potentials must use a reproducible benchmark protocol.

The benchmark definition should record:

- reference atomic system;
- atom count;
- composition;
- GPUMD input;
- timestep;
- number of steps;
- ensemble;
- hardware model;
- GPU count;
- GPUMD version;
- relevant software environment.

The same benchmark must be used when comparing candidates within a campaign unless the report explicitly marks results as non-comparable.

### 54.2 Performance reporting

For each finalist, the campaign should report both:

- total benchmark wall time; and
- a normalised throughput measure such as atom-steps per second.

This allows users to estimate the practical cost of subsequent large-scale simulations.

### 54.3 Priority relative to accuracy

GPUMD execution speed is not a substitute for model quality.

The preferred ordering is:

1. satisfy mandatory fitting-accuracy gates;
2. satisfy mandatory physical-property and stability gates;
3. compare scientifically acceptable candidates on secondary objectives such as GPUMD simulation speed, model complexity, and resource cost.

A slower model with materially better required accuracy must not be rejected solely in favour of a faster but less accurate model.

When two models are scientifically comparable within declared tolerances, GPUMD performance may be used as an important tie-breaker or secondary optimisation objective.

---

## 55. Campaign Stopping Criteria

A training campaign shall stop according to explicit criteria.

Possible stopping conditions include:

- maximum number of trials;
- resource budget exhausted;
- wallclock campaign budget exhausted;
- no objective improvement for N trials;
- optimiser convergence;
- target fitting thresholds achieved;
- all hard property gates achieved;
- no meaningful Pareto improvement;
- search-space exhaustion;
- campaign failure (including exhausted retry policy);
- manual stop.

Store an explicit terminal reason (budget, goal/convergence, no improvement, search exhaustion, failure or manual stop). Reconcile all outstanding attempts to evaluated or terminal-failed records before final ranking/promotion; never bypass the batch barrier.

---

## 56. Incomplete Campaigns

A campaign may terminate without an acceptable model.

Possible outcomes include:

- no candidate passed hard gates;
- budget exhausted;
- too many training failures;
- physical-property target cannot be reproduced;
- dataset appears insufficient.

The stage must report this explicitly.

When no actually trained and fully validated candidate passes every mandatory gate, the campaign must report **no acceptable NEP** and must not promote the least-bad trial.

---

## 57. Dataset Deficiency Detection

The campaign should identify signals from verified Training and Validation evidence that the problem may lie in the dataset rather than hyperparameters.

Possible evidence includes:

- all parameter configurations fail in the same structure family;
- irreducible test error plateau;
- property errors remain systematic across model complexity;
- one composition region dominates residual error;
- virial errors remain poor despite loss-weight exploration;
- models are unstable around configurations absent from training.

The stage may emit structured recommendations such as:

- additional strained structures required;
- more defect examples required;
- composition region underrepresented;
- virial-labelled data insufficient.

These recommendations should be passed to higher-level workflow or future active-learning logic.

They are not automatically executed by the training stage.

---

## 58. Reproducibility

A campaign must record enough information to reproduce any candidate.

At minimum:

- dataset_id;
- exact dataset artifacts;
- MLIP backend/version;
- executable identity;
- effective training input;
- hyperparameters;
- random seed;
- environment/software versions;
- property-reference set;
- property protocols;
- optimisation algorithm/version;
- trial proposal history.

---

## 59. Checkpointing

Where supported, model-training checkpoints should be retained according to policy.

Checkpoint metadata shall include:

- model_run_id;
- training progress;
- backend version;
- creation time;
- artifact hash.

Checkpoints may support:

- interruption recovery;
- multi-fidelity continuation;
- retrospective analysis.

Checkpoint retention should be configurable due to storage cost.

---

## 60. Storage and Retention

Always retain for completed candidates:

- effective training input;
- final potential/model artifact;
- model artifact hash;
- trial metrics;
- trial provenance.

Optional artifacts may include:

- checkpoints;
- detailed loss histories;
- intermediate model snapshots;
- scheduler logs.

The campaign shall define retention rules for failed and pruned trials.

At least enough data must remain to explain their outcome.

---

## 61. Training Logs and Observability

The user should be able to inspect a live campaign summary showing:

- total proposed trials;
- pending;
- queued;
- running;
- evaluating;
- completed;
- failed;
- pruned;
- current best candidates;
- current Pareto front;
- resource consumption;
- remaining budget.

For each running candidate, display where available:

- hyperparameter summary;
- training progress;
- current losses;
- elapsed time;
- estimated time remaining.

---

## 62. Campaign Reports

A completed campaign report shall include:

### Dataset

- dataset_id;
- train/test counts;
- elements;
- label availability;
- dataset statistics.

### Search

- optimised parameters;
- parameter ranges;
- optimisation strategy;
- number of trials;
- resource budget.

### Outcomes

- completed/failed/pruned trial counts;
- best fitting metrics;
- best property metrics;
- GPUMD simulation runtime/throughput for finalists;
- hard-gate results;
- promoted models.

### Hyperparameter analysis

- parameter sensitivity;
- promising ranges;
- failed regions;
- performance/cost trade-offs.

### Physical properties

For every configured target:

- reference value;
- reference provenance;
- predicted values for finalists;
- absolute/relative/normalised errors;
- gate result.

### Reproducibility

- campaign_id;
- dataset_id;
- backend/version;
- optimiser/version;
- software version.

---

## 63. State Model

The authoritative project state should include:

### Datasets

- dataset_id;
- parent dataset;
- manifest;
- artifact locations;
- status.

### Campaigns

- campaign_id;
- dataset_id;
- search_space_id and search space;
- objective_id and objective;
- target_set_id;
- budgets;
- status and terminal reason;
- immutable batch proposals and barrier state;
- optimiser state.

### Trials

- trial_id;
- model_run_id;
- hyperparameters;
- state;
- metrics;
- artifact identity.

### Attempts

- distinct Training and Validation run identities and scheduler/resource execution histories, persisted through `StateStore`.

### Property references

- target values;
- protocols;
- provenance.

### Property evaluations

- model_run_id;
- property_id;
- result;
- error;
- execution provenance.

State updates must be transactional.

---

## 64. Idempotence

The stage shall be idempotent.

Restarting dataset assembly must not create duplicate datasets.

Restarting a campaign must not duplicate existing model trials.

Restarting the controller must not duplicate active scheduler jobs.

Re-evaluating a property may reuse a valid existing evaluation when model and protocol identities match.

---

## 65. Debug and Test Mode

A deterministic debug mode should exercise:

- dataset assembly;
- invalid/missing DFT label rejection;
- model proposal;
- simulated successful training;
- simulated training failure;
- retry;
- pruning;
- property evaluation;
- hard-gate pass/fail;
- campaign resume;
- promotion.

Debug artifacts must be clearly isolated from production optimisation memory and promoted-model registries.

---

## 66. Testing Requirements

### 66.1 Dataset extraction tests

Verify:

- energy extraction;
- force extraction;
- virial conversion;
- units;
- atom/species consistency;
- missing-label rejection.

### 66.2 Identity tests

Verify:

- DFT result change changes dataset_id;
- train/test membership change changes dataset_id;
- hyperparameter change changes model_run_id;
- resource-only change behaves according to backend determinism policy.

### 66.3 Optimiser tests

Verify:

- no duplicate proposals;
- conditional parameters;
- resume state;
- deterministic seeded behaviour;
- budget enforcement;
- asynchronous candidate Validation, batch-wide terminal barrier, and persisted next proposals before submission;
- exclusion of fabricated/failed observations and retention of measured gate failures.

### 66.4 Scheduler tests

Verify concurrent training, retry, controller resubmission, and reconciliation.

### 66.5 Property tests

Use deterministic reference potentials or analytic fixtures to verify:

- lattice constants;
- elastic constants;
- formation enthalpy conventions;
- error normalisation;
- hard gates.

### 66.6 Ranking tests

Verify that promotion obeys declared objectives and gates exactly.

---

## 67. MLIP Backend Interface

Future implementations should expose a backend contract with operations such as:

- validate_config();
- render_training_input();
- materialise_dataset();
- submit_or_launch_training();
- parse_progress();
- detect_completion();
- parse_model_artifact();
- calculate_fitting_metrics();
- load_model_for_property_evaluation();
- estimate_model_complexity();
- expose_backend_version();

NEP-specific syntax should not leak into campaign orchestration.

---

## 68. NEP-Specific Capability Expectations

Without prescribing implementation details, the NEP backend must support optimisation of scientifically important NEP parameters including, where exposed by the chosen NEP version:

- radial and angular cutoffs;
- descriptor orders and basis sizes;
- angular expansion settings;
- neural-network size;
- loss-function weights;
- ZBL configuration;
- element/type weighting;
- population/batch/generation settings;
- charge mode where applicable.

All rendered NEP inputs must be derivable from the recorded effective configuration.

---

## 69. Future Multiple-Backend Campaigns

The architecture should eventually allow a dataset to train different MLIP families.

A campaign may compare:

- NEP variants;
- other GPU-oriented MLIPs;
- other supported potential families.

Cross-backend comparison requires common:

- dataset identity;
- fitting metrics;
- property metrics;
- cost metrics;
- validation gates.

Backend-specific losses are supplementary and should not be the sole comparison basis.

---

## 70. Relationship to the Validation Stage

Training fits one candidate; Validation evaluates its verified artifact against known DFT labels and physical-property references. Candidate Validation starts asynchronously as Training finishes, and the dataset-owned campaign updates its optimiser only at the batch-wide terminal barrier. Required property tests should be meaningful, reproducible and comparatively affordable.

Standalone Validation may subsequently evaluate an explicit model ID against the same pure-element CSV and held-out DFT reference contract without restarting the campaign. Broader alloy properties and unreferenced long MD, thermal or stability simulations belong to Simulation. Only fully validated eligible models can be promoted. Simulation is a separate later stage applying an accepted model to unknown scientific quantities; it may reuse the same engine-neutral library jobs and tracked executor without changing their scientific protocols.

---

## 71. Relationship to Active Learning

Future active learning may use training-stage evidence to request new DFT data.

Useful signals include:

- structure-family residual errors;
- composition-dependent test error;
- property failures;
- model ensemble disagreement;
- hyperparameter-insensitive systematic error.

The training stage shall expose these signals in machine-readable form.

It shall not itself modify the immutable dataset.

A higher-level workflow must create a new dataset generation/selection/DFT cycle.

---

## 72. Acceptance Criteria for an Immutable Dataset

A dataset is valid only when:

- every structure is linked to a verified DFT calculation;
- all mandatory labels are present;
- all values are finite;
- force arrays match atom counts;
- virial conventions are explicit;
- train/test identities are disjoint;
- dataset statistics are generated;
- exclusions are reported;
- dataset_id and manifest are written;
- artifacts are immutable.

---

## 73. Acceptance Criteria for a Candidate Potential

A candidate potential is valid only when:

- dataset_id is known;
- effective training configuration is recorded;
- training completed according to backend criteria;
- final model artifact exists;
- model artifact hash is recorded;
- model can be loaded;
- required fitting metrics are available;
- all required configured property evaluations are complete and verified (pending evaluations do not constitute candidate completion);
- execution/training provenance is complete.

---

## 74. Acceptance Criteria for a Training Campaign

A campaign is successfully complete only when:

- all active scheduler jobs are reconciled;
- campaign budget/stopping condition is resolved;
- all completed trials are in optimisation memory;
- every candidate in the final batch is fully evaluated or terminal-failed, and all required property targets were evaluated for eligible finalists;
- hard gates were evaluated;
- ranking or Pareto selection was completed;
- promoted candidate identities are explicit;
- no promoted candidate has unresolved required metrics;
- campaign report is written;
- optimiser state and full trial history are preserved.

A campaign may complete with **no promoted model** if none satisfies its acceptance policy.

---

## 75. Non-Goals

The training stage shall not:

- fabricate missing DFT data;
- change the composition or geometry of DFT structures to improve fit;
- merge incompatible DFT calculations into one dataset;
- optimise solely for training loss by default;
- silently change property targets;
- require user-authored validation structures, hashes or numerical job settings;
- evaluate unlisted seed phases or require unlisted property targets;
- accept multielement physical-property targets;
- promote a model because it is merely the most recently trained;
- discard failed hyperparameter trials from memory;
- rerun identical trials unnecessarily;
- mutate a finalised dataset in place;
- assume one hyperparameter configuration transfers unchanged between datasets;
- use material-property targets without a defined calculation protocol;
- bypass candidate Validation or implement the separate Simulation stage.

---

## 76. Master Design Principle

The training stage should answer one question:

**Given a fixed, trustworthy DFT dataset, have we trained and systematically searched the potential space well enough to identify models that reproduce both the first-principles labels and the material properties that matter for the intended simulations, with full provenance and without wasting prior optimisation experience?**

Every future implementation decision for the training stage should be judged against that requirement.
