# NEPFlow MD-to-Phase-Field Modelling — Master Product Design Document

**Document status:** Master PDD (target architecture; not an implementation claim)  
**Applies to:** The Simulation and Multiscale workflow, downstream of accepted interatomic potentials  
**Development branch:** multiscale, based on dev; eventual integration into dev by reviewed pull request  
**Initial scientific validation system:** binary BCC W–Cr; no chemistry-specific behaviour in production code  
**Date:** 2026-12-01  
**Governing documents:** [Master PDD](MASTER_PDD.md), [Codebase Architecture and Style PDD](CODEBASE_ARCHITECTURE_AND_STYLE_PDD.md), [Training PDD](TRAINING_PDD.md), [Structure Generation PDD](STRUCTURE_GENERATION_PDD.md).

---

## 1. Purpose and product vision

NEPFlow shall connect validated atomistic interatomic potentials to quantitatively parameterised continuum materials simulations. It shall transform atomic-scale calculations into transferable thermodynamic, interfacial, elastic and kinetic material models, then execute, validate and analyse phase-field simulations over length and time scales inaccessible to direct MD.

The initial application is spinodal decomposition of substitutional solid solutions. The long-term product shall support multiple chemical components, multiple phases and relevant structural order parameters, coherent and incoherent transformations, polycrystals and other mesoscale phenomena. The initial binary implementation shall not pretend that all these capabilities already exist.

The workflow shall be a scientific orchestration and parameterisation system, not a replacement for GPUMD, CALPHAD libraries or established PDE solvers. Direct atomistic simulation remains appropriate where atomic resolution is necessary. The continuum model is a coarse-grained prediction with a declared range of validity, not a larger MD trajectory.

The product shall enable a researcher to:

1. Select an explicitly accepted MLIP and define a material system and target phenomena.
2. Design, execute and analyse reproducible atomistic property campaigns.
3. Construct thermodynamically consistent material models, preserving the distinction between homogeneous, constrained and equilibrium properties.
4. Assemble a versioned continuum material package with uncertainties, units and provenance.
5. Generate phase-field problems independently of how the parameters were obtained.
6. Run and resume validated solver jobs locally or on HPC.
7. Analyse microstructure evolution and compare predictions against atomistic and experimental evidence.
8. Identify missing or unreliable properties and request additional atomistic work without silently modifying the accepted model.

No source modification to GPUMD, MatPL or a phase-field solver is required for the initial scope. Parallel NEP VC-SGC development is explicitly deferred.

## 2. Scope, release boundaries and governing principles

### 2.1 Initial release (M1)

- Isothermal, single structural phase, binary substitutional solid solution; phase separation between compositions within that phase.
- A composition-conserving Cahn–Hilliard model with periodic or explicitly specified impermeable boundaries.
- Homogeneous chemical free energy, isotropic positive gradient coefficient, declared constant mobility, and optional coherent elasticity after chemical-only verification.
- Small GPUMD/NEP MC/MD, MD and static calculations executed as independent property jobs; no dependence on massively parallel MC.
- One production continuum backend (MOOSE) and a small independent reference solution (FiPy or an analytical/spectral test fixture). A second production backend is not a release requirement.
- Binary W–Cr as a versioned example/validation campaign, plus synthetic and at least one non-W–Cr fixture proving that no chemical identities are embedded in the scientific engine.
- Explicit import of vetted experimental or CALPHAD data, if authorised by the campaign specification. A purely illustrative model may use synthetic inputs, but may not claim predictive material accuracy.

### 2.2 Subsequent releases

M2 adds composition/temperature-dependent gradient coefficients, anisotropic coherent elasticity, calibrated mobility, physical time, uncertainty propagation and validated 3D production workflows.

M3 generalises to multicomponent substitutional systems using independent composition coordinates, matrix gradient and mobility models and the correct constrained thermodynamic Hessian. It adds additional phases and nonconserved order parameters only through an appropriate multiphase formulation (e.g. KKS or grand-potential methods), with separate equilibrium/interface/mobility validation.

Later releases may address grain boundaries, grain growth, heterogeneous nucleation, irradiation defect fields, non-isothermal evolution, interstitial sublattices, vacancy supersaturation, plasticity and coupling to other continuum frameworks. These are distinct physics extensions, not switches to enable without supporting data.

### 2.3 Scientific and engineering invariants

- Chemical symbols, component order, reference component, phases, prototypes, temperature/pressure grids, potential and experimental targets are data. Never hardcode W, Cr, BCC or any test composition in generic workflow code.
- An engine adapter declares actual capabilities and limits. A generic schema can represent more species than a particular engine can sample; reject unsupported requests at planning, never silently reduce the system.
- Separate model validation (known reference targets) from production Simulation (new properties). The multiscale workflow does not promote models, change training data or overwrite the accepted potential.
- Every published number must identify the ensemble, thermodynamic potential, phase constraint, reference state, temperature, composition, uncertainty and source.
- No automatic fallback to ideal solutions, invented coefficients, copied labels, zero stress, default diffusion constants, reduced chemistry or alternate solver. An explicitly selected alternative is a new scientific specification with independent provenance and eligibility checks.
- Convergence, sampling and applicability are separate from process success. A job with exit code zero is not necessarily a scientifically valid result.
- Reuse existing NEPFlow state, scheduler, artifact, configuration, error and logging services. Avoid parallel implementations of shared concerns.
- Separate scientific work from resource policy; preserve exact commands, software versions, seeds, units and hashes. Do not use filesystem presence as state.
- Predictive claims are tiered: numerical verification, qualitative materials demonstration, quantitative thermodynamics/morphology, and quantitative physical kinetics. Passing one tier does not imply passing another.

## 3. End-to-end workflow and dependency graph

The Multiscale workflow is an opt-in downstream campaign, not a mandatory continuation of Training or Validation. It can start with an existing accepted potential, and it can reuse previously accepted property artifacts without repeating calculations.

| Step | Responsibility | Required dependency | Produced artifact |
|---|---|---|---|
| 0 | Campaign definition and eligibility | accepted model and validation evidence | campaign specification, capability/preflight report |
| 1 | Atomistic experimental design | step 0 | immutable property job plan and structures |
| 2 | Chemical thermodynamics | steps 0–1 | homogeneous and equilibrium datasets, free-energy model |
| 3 | Gradient/interface energetics | steps 0–2 | gradient model, interface validation |
| 4 | Elastic and volumetric properties | steps 0–1 | stress-free reference and elastic model |
| 5 | Mobility and kinetics | steps 0–2; defects as required | mobility model or declared dimensionless-time policy |
| 6 | Material model assembly and export | 2–5, according to requested physics | accepted continuum material package |
| 7 | Phase-field problem preparation and verification | step 6 | solver-ready problem, verification records |
| 8 | Production simulation | step 7 | checkpointed fields and diagnostics |
| 9 | Analysis, validation and iteration | step 8 | scientific report, property-gap requests |

Steps 2, 4 and early defect calculations in step 5 can run concurrently. Step 3 requires a defensible thermodynamic baseline to separate chemical, elastic and gradient effects. Steps 4 and 5 are mandatory only for the corresponding enabled physics, not mandatory computational work for a chemical-only demonstrator. Explicitly disabled physics are part of the specification; missing enabled inputs are blocking errors.

## 4. Software and dependency strategy

Use Python 3.11+ in accordance with repository requirements. Maintain optional, capability-scoped dependency groups and reproducible environment manifests; do not impose expensive solver, MPI or GPU dependencies on normal potential-training installations. Select compatible versions through a reproducible installation and verification matrix; documentation versions and executable versions must be recorded together. No untested version is declared supported merely because it is current.

| Step | Required software/libraries | Optional or later capability | NEPFlow-owned development |
|---|---|---|---|
| 0 | Python, existing NEPFlow config/state/domain, hashlib/JSON | environment/container tooling | typed spec, eligibility and preflight |
| 1 | ASE, NumPy, SciPy; existing structure generators and shared identities | pymatgen, icet for SQS/cluster expansions | phase/composition/size design, specialised property structures |
| 2 | GPUMD with compatible ordinary energy NEP, NumPy, SciPy; pycalphad for CALPHAD | ESPEI for fitted assessments/UQ; icet/mchammer for independently validated lattice surrogate; phonopy for explicitly selected vibrational method | MC campaigns, constraints, statistical analysis, integration, thermodynamic model/derivative verification |
| 3 | GPUMD or verified ASE-compatible energy calculator; NumPy, SciPy | restrained sampling/umbrella tool or custom bias implementation; independent interface free-energy methods | wave generation, coarse-graining, restrained estimation, elastic subtraction and fitting |
| 4 | GPUMD, ASE, NumPy, SciPy | spglib for symmetry; phonopy for declared vibrational calculations | stress/strain workflows, finite-T elasticity and reference lattice fitting |
| 5 | GPUMD/verified MD engine, ASE NEB, NumPy, SciPy | LAMMPS-MatPL for MD if validated; kMC backend selected by capability; assessed mobility databases | defect/jump planning, correlation-aware transport estimation, mobility fitting |
| 6 | Python, NumPy, SciPy, pycalphad where selected | ESPEI, h5py for large tables | common material schema, validation and export |
| 7 | MOOSE built with phase_field; solid_mechanics module when enabled; PETSc/libMesh/MPI supplied by compatible MOOSE distribution | FiPy and its selected linear solver for independent small reference; SymPy for checked derivative generation | problem generation, expression/table adapter, benchmark harness |
| 8 | MOOSE application, scheduler (Slurm on HPC), compatible MPI | CPU/GPU solver backend only after verification; site containers | tracked execution, checkpoints, resource estimates |
| 9 | NumPy, SciPy, matplotlib; h5py/meshio or verified reader for selected field format | ParaView, PyVista, xarray, Dask for larger analysis | field metrics, uncertainty, reports and convergence comparisons |
| All | existing pytest/Ruff and applicable Pyright gates | external GPUMD/MOOSE/Slurm integration tests | scientific regression suite, provenance, documentation |

GPUMD is the initial atomistic backend because existing VC-SGC capability addresses chemical sampling. LAMMPS-MatPL is optional for large MD/static tasks; current parallel NEP MC is not assumed suitable for VC-SGC. ASE is a structure/analysis interface, not itself a guarantee that any calculator supports NEP or correct stress. pycalphad evaluates CALPHAD models and equilibria; ESPEI fits supported model parameters to appropriate data but does not automatically infer an unstable free-energy branch from mixed-phase samples. FiPy is useful for prototypes and cross-checks; MOOSE is the selected production framework because of its split Cahn–Hilliard and mechanics capabilities. MOOSE runs through its own verified executable and environment, not a required Python import.

HPC installations shall use site-specific module/container manifests; build and run compiler/MPI compatibility must be checked. Record executable SHA or trusted immutable version, library versions, compiler, precision, GPU architecture, scheduler allocation and software license/data redistribution restrictions. Prefer job-level resource requests; avoid heavy work on login nodes. No site-specific account, path or GPU count belongs in domain code.

## 5. Step 0 — Campaign definition and model eligibility

### Inputs

- Explicit accepted model_run_id and potential artifact hash; validated species, phases, configurations, temperature, pressure/strain domain and property evidence.
- Alternatively, import an external potential into the normal artifact/validation system and obtain explicit acceptance for the intended scope. Existing W–Cr potential is not accepted by filename alone.
- Ordered components and reference component; phase identifiers, structure prototypes, occupancies/sublattices and composition basis; independent coordinates on the simplex.
- Scientific domain: temperature, pressure or mechanical boundary, composition points/ranges, phases, defects, target observable(s), requested time interpretation and continuum length scale.
- Property sources and estimation methods; physical/numerical tolerances; repetitions; sampling and compute budgets; solver and execution profiles.

### Requirements

Preflight shall check engine capability, species ordering/mapping, cutoff, model family, thermodynamic phase domain, required methods, executable version, resources and requested physics. Unsupported combinations must fail before jobs are submitted. General chemistry support must not imply a general multicomponent MC backend; the GPUMD adapter shall enforce version-specific limitations (ordinary energy NEP and documented species limits).

Review relevant model validation beyond global energy/force RMSE: mixing enthalpies and curvature, phase stability, finite-temperature pressure/volume, elastic response, defects and segregation as needed. Check independent references and uncertainties. Explicitly assess missing magnetic, electronic, vibrational or other contributions when material physics requires them. A nonmagnetic NEP may implicitly reflect its training states but cannot be assumed to predict magnetic disorder thermodynamics.

Output a coverage/eligibility report with admitted and excluded regimes, planned property dependencies, compute budget and approval status. Refuse predictive execution if the selected model has not passed required gates for enabled physics.

## 6. Step 1 — Atomistic experimental design and execution

Generate a deterministic manifest of property jobs by phase, composition, temperature, cell geometry, size, seed, ensemble and protocol. Reuse existing structure-generation contracts and structure hashes; extend them for phase-labelled, equilibrated disordered cells, prescribed concentration waves, interfaces and defect/jump structures where necessary.

Record requested and realised composition, atom count and species map independently. For fixed composition, enforce exact feasible integer counts or an explicitly declared rounding policy. Sample independent chemical and displacement seeds. Validate the lattice, PBC, volume, minimum separations and potential cutoff against cell dimensions. Do not confuse initial random/SQS configurations with thermally equilibrated homogeneous states.

Plan small/medium cells and independent replicas before any large-cell campaign. Determine finite-size and sampling convergence using progressively enlarged cells, independent starts, equilibration and production windows. Record temperature, stress, composition, energy, acceptance, time correlation and phase diagnostics. For MC/MD, count attempted and accepted moves and sweeps per atom; MD steps are not an equivalent physical chemical-diffusion clock.

Adapters shall materialise exact engine inputs, parse native outputs into typed observations, validate completeness, and record command, seed, model hash, scheduler and version. Use the existing tracked job execution and atomic publication services. Separate controller walltime from worker walltime, persist attempts and stop/retry decisions. Retry resource failures only under declared policy; changed science creates a distinct calculation variant.

Output immutable structures, job definitions and raw/parsed data with units and sampling provenance. A partial campaign cannot masquerade as a completed property grid.

## 7. Step 2 — Chemical thermodynamics (critical scientific path)

### 7.1 Required outputs

- Phase-specific homogeneous free energy versus independent composition and temperature, with a stated reference pressure/volume and reference state.
- First derivatives (diffusion potentials) and constrained Hessian; uncertainties and valid domain.
- Equilibrium free energies, coexistence compositions and binodal, reported separately from the homogeneous model.
- Chemical spinodal; optional coherent spinodal only after elastic coupling.
- Fitted, evaluable model with derivative consistency, machine-readable data and fit diagnostics.

### 7.2 Sampling routes

Implement a GPUMD MC/MD property adapter for canonical, SGC and VC-SGC where supported. Use fixed composition for appropriate reference measurements, SGC for stable homogeneous branches, and VC-SGC for intermediate-composition sampling and thermodynamic integration. A VC-SGC scan shall vary bias across composition and temperature; calibrate using measured composition, not assumed target. Preserve engine-specific bias definitions, reference species, exact parameter values and signs. Validate the actual installed GPUMD revision and acceptance formula (including relevant known bug fixes) against a controlled reference before using free-energy derivatives.

Define the general equilibrium distribution in terms of the appropriate unbiased potential and a known bias B(c). For a constant-temperature composition-biased distribution proportional to exp[-β(F(c)+B(c))], a smooth, locally concentrated distribution gives F'(c*) = -B'(c*) at its mode; a mean-based estimator requires the appropriate ensemble derivation and finite-size treatment. For an exact discrete finite-N profile, recover free-energy differences from probabilities corrected for the known bias (and normalisation), with overlapping windows. Generalise to composition vectors and independent exchange coordinates; never assume two packages' phi/kappa normalisations are equal.

Document the conversion from the engine's actual bias to eV/atom, J/mol and the derivative with respect to the chosen composition coordinates. Use analytic bias derivatives only where justified; tests shall include sign reversal and species-reference changes. Record all units, including whether the bias is dimensionless or energetic, and whether N refers to all atoms or the sampled sublattice.

Analyse stationarity, autocorrelation/effective sample size, block uncertainty, repeat agreement, acceptance, composition histograms and overlapping windows. Include approach from different initial states where metastability/hysteresis is possible. Permit declared adaptive extension of sampling within budget; do not treat more steps alone as proof of convergence.

### 7.3 Recovering the homogeneous branch

The global equilibrium free energy of a macroscopic system in a miscibility gap is convexified by phase separation. Finite-size VC-SGC free energies can contain interface/coherency terms. Neither can simply be used as the local nonconvex homogeneous free energy in Cahn–Hilliard.

A global composition constraint alone does not enforce spatial homogeneity. Use one or more explicitly selected routes:

1. Stable homogeneous branches from direct MC/MD, with an assessed CALPHAD model constrained by other independent data; unstable continuation must be labelled model-dependent.
2. Spatially constrained or restrained sampling of concentration modes/local fields, with derivation of restraint removal, coarse-graining scale, finite-size effects and the meaning of the resulting constrained free energy. A new restraint method is a research task; native GPUMD support is not assumed.
3. A validated lattice/cluster-expansion surrogate sampled under appropriate homogeneous constraints, with a documented treatment of vibrational/elastic contributions and cross-validation against off-lattice NEP.
4. Import a vetted phase-specific assessed CALPHAD free-energy model as an independently declared source, not an automatic fallback and not labelled NEP-derived.

Check spatial concentration variance, structure factor at low wavevectors, local phase/order diagnostics and cell-size dependence. A homogeneous unstable branch is a coarse-grained, constrained object; state the coarse-graining convention. A fit that invents negative curvature from mixed-phase data alone is not admissible. Equilibrium coexistence and homogeneous curvature require independent evidence.

### 7.4 Integration and fitting

Integrate diffusion-potential measurements along composition paths using an explicitly chosen reference. Anchor pure-component/phase energies with a consistent reference (or state the affine gauge freedom for a single-phase fixed-composition model). Multiphase equilibria require consistent relative phase offsets. In multicomponent models, enforce a common differentiable scalar free energy, symmetric cross derivatives and path-independence within uncertainty.

For substitutional phases, a CALPHAD Redlich–Kister or other declared excess model is a suitable starting family: pure/reference terms, configurational entropy and excess interactions. Fit against appropriate thermochemical/diffusion-potential data; avoid double counting entropy already included in sampled free energies. Use pycalphad for phase-specific model evaluation, chemical potential and equilibrium computations; use ESPEI when its selected data model/likelihood supports the observations, otherwise implement a transparent weighted fit to the data with SciPy and export a supported representation. Validate the resulting TDB or equivalent model against the fitted evaluator.

At fixed pressure the sampled property is Gibbs free energy; fixed volume yields Helmholtz free energy. Conversion to a continuum Helmholtz reference-density model requires a documented mechanical convention; do not mix ensembles or add elastic energy twice. In M1, a constant reference molar volume and small-strain approximation may be used only if justified and recorded. Check endpoint logarithms, derivatives, interpolation, extrapolation limits and uncertainty in curvature; no silent numerical clipping.

For a binary homogeneous branch the chemical spinodal is f''=0. For multicomponent compositions it is the loss of positive definiteness of the Hessian restricted to the composition tangent space. Binodals are obtained from common tangents (binary) or equal diffusion potentials and appropriate tangent-plane conditions (general), not from spinodal conditions. Report phase restrictions and distinguish globally stable versus metastable phase equilibria.

## 8. Step 3 — Gradient and interfacial energetics

The continuum gradient energy shall initially use a scalar positive coefficient for a binary isotropic solid solution, and eventually a symmetric positive semidefinite matrix/tensor in the independent composition space. The coefficient is defined by the energy density term 1/2 grad(c)^T K grad(c); its symbol is K_grad (not MC bias kappa).

Required research methods:

- Generate periodic concentration modulations with specified mean, amplitude, wavevector/direction, reference lattice and exact realised composition. Use multiple wavelengths, amplitudes and independent configurations; record actual Fourier amplitudes and sample window.
- Obtain finite-temperature constrained **free-energy** differences, for example via restrained thermodynamic integration or validated equilibrium fluctuation response in stable homogeneous regimes. Static or relaxed potential-energy differences can provide explicitly labelled zero-temperature estimates only.
- In the binary, small-amplitude, isotropic, constant-K case, c=c0+A sin(kx) implies Δf=A²[f''(c0,T)+K_grad k²]/4 plus the elastic contribution and higher-order terms. Fit in a regime with wavelength much larger than the interaction cutoff/coarse-graining scale. Verify amplitude linearity in A², wavevector range, temperature dependence and finite-size convergence.
- Where using stable-phase structure factors, derive and validate the fluctuation normalisation from the chosen coarse-grained field and ensemble. Do not use unstable growing fluctuations as an equilibrium spectrum.
- Subtract or independently model coherency/strain contributions using matched mechanical conditions and the elastic model. Directional data and mechanical controls help distinguish elasticity from intrinsic gradient anisotropy.
- Cross-check against independently calculated planar interface free energies and composition profiles under matched temperature, orientation, phase and coherency conditions. Distinguish excess energy from excess free energy; account for interface multiplicity and cell dimensions.

For a stress-free planar equilibrium interface with constant K and bulk grand-potential excess Δω(c), the square-gradient model predicts γ=integral sqrt(2 K Δω(c)) dc between coexistence endpoints. Use this relation only under its assumptions and report deviations. A single interfacial energy generally does not uniquely identify a composition-dependent or anisotropic K.

Output model, uncertainty, units J/m for dimensionless c, valid length/composition/temperature domain, fitting residuals and validation report. Numerical interface broadening or arbitrary K rescaling must not be represented as physical material data. A phenomenological value is allowed only if explicitly supplied for a qualitative scenario, not predictive mode.

## 9. Step 4 — Elastic and volumetric properties

Generate independent finite-temperature reference cells at declared composition/phase and pressure, and estimate stress-free lattice parameters, thermal expansion, reference molar/atomic volume and elastic stiffness. Use GPUMD static strain-stress or equilibrated finite-T strain/stress calculations; distinguish isothermal versus adiabatic constants, relaxed versus frozen chemical/structural response, finite prestress and strain convention. Record equilibration and sampling for each strain, uncertainty and mechanical boundary conditions.

Use symmetry to reduce the fit where justified by the declared phase (cubic has C11, C12, C44), but use general tensor representations internally. Validate symmetry, mechanical stability on the valid branch, strain linearity, unit and stress-sign conventions, Voigt order and engineering shear factors. A mechanically unstable branch is a reportable result, not a tensor to silently stabilise.

Define stress-free eigenstrain relative to a declared reference lattice (for isotropic cubic mismatch at small strain, approximately (a(c,T)-a_ref)/a_ref times the identity). Include crystal orientation and tensor transformation for anisotropic or polycrystalline models. Distinguish stress-free chemical data from constrained elastic energy so that misfit is not counted twice.

For coherent elasticity, solve mechanical equilibrium div(σ)=0 with σ=C(c,T):(ε-ε*) and elastic density 1/2(ε-ε*):C:(ε-ε*). Supply consistent composition derivatives including composition-dependent C and eigenstrain. Define fixed macroscopic strain, prescribed stress or relaxed periodic cell; these are not interchangeable. Validate against analytic inclusions or laminates and atomistic matched-boundary tests.

Output reference volume, elastic tensor and eigenstrain functions with uncertainties and symmetry metadata. Report coherent spinodal only for a specified mechanical boundary, orientation and perturbation direction; the elastic contribution to the stability kernel can be nonlocal and direction-dependent.

## 10. Step 5 — Chemical mobility and physical time

M1 permits an explicitly specified constant positive mobility for qualitative morphology and numerical tests. Normalised mobility means simulation time is dimensionless unless an independently supported conversion exists. MC swap rates and accelerated MC/MD steps shall never be equated to physical diffusion.

For physical kinetics:

1. Determine defect formation free energies and equilibrium vacancy concentrations (or specify non-equilibrium defects explicitly), relevant charge/magnetic states and chemical reference reservoirs.
2. Identify representative migration pathways and local chemical environments. Use ASE NEB or another verified backend with the accepted potential to compute barriers, converged endpoints/saddles and prefactors where justified. A 0 K NEB barrier alone is not a finite-T jump-rate model.
3. Use MD where enough physical diffusion events are sampled; estimate tracer/collective diffusion from unwrapped trajectories with drift correction, suitable time regime and statistical uncertainty. At low event rates use a validated activated-rate or kMC approach; establish detailed balance and environment coverage.
4. Determine chemical Onsager mobilities with correlation effects and vacancy mechanism included, or an explicitly justified approximation with its limitations. Tracer diffusivity, interdiffusion coefficient and phase-field mobility are different quantities. In binary constant-density conventions D_chem=M f''; negative effective chemical diffusion inside the spinodal is compatible with positive M. Do not fit negative mobility from an unstable chemical diffusivity.
5. Fit composition/temperature dependence, test positive semidefiniteness on the composition tangent space, conservation of site fractions and appropriate symmetry/reciprocity. Validate against independent MD/kMC or experimental diffusion evidence, including uncertainty and range.

Use physically calibrated time only once transport and thermodynamic conventions agree. Do not infer mobility from the VC-SGC schedule. Radiation-enhanced transport, vacancy supersaturation and other non-equilibrium effects require explicit extra state and are outside M1.

## 11. Step 6 — Continuum material model contract

An immutable material_model_id shall identify a complete parameter package for explicitly enabled physics. It shall reference the accepted potential and every property observation/model, reference data, model family, fit code/version, uncertainty and validation result.

Required information:

- schema/version, component order, reference component, independent composition basis and phase labels;
- thermodynamic potential and mechanical reference, molar/atomic volume convention, temperature/pressure valid ranges;
- differentiable free-energy evaluator (or supported representation), gradient model, mobility/time policy, elastic/eigenstrain models if enabled;
- coefficient units, tensor bases, derivative contracts, interpolation and extrapolation policy;
- statistical/model-form uncertainty, covariance where available, provenance, checksums, validation gates and allowed use tier;
- explicit disabled physics and externally supplied assumptions, not missing fields masquerading as defaults.

Canonical interchange uses dimensionless atomic/site fractions and SI for continuum properties: T in K, length in m, time in s for physical runs, f in J/m³, K_grad in J/m, C in Pa, strain dimensionless. Atomic observations retain original units and a central conversion (eV/atom to J/mol uses Avogadro constant and electronvolt conversion; J/mol to J/m³ uses declared reference molar volume). In the formulation ∂c/∂t=div(M grad μ), μ=δF/δc in J/m³ and M in m⁵/(J s). Any different solver scaling must be documented, invertible and tested. Dimensionless runs define their own scales and may not be labelled seconds. Use distinct names for MC kappa, gradient coefficient and diffusion quantities.

Use human-readable JSON manifests and portable tables; HDF5 or another explicitly selected scalable field format for large arrays. Schema migrations shall be versioned. Store a supported TDB alongside derived parameters when CALPHAD is selected. Solvers consume the material package, not scattered raw MD output. A material model may be reused across many continuum cases without recomputing properties. New fits or changed scientific choices create new IDs.

Provide analytic or automatic derivatives where practical; verify them against independently calculated finite differences, including simplex and endpoint behaviour. Tables require consistent smooth interpolation, no unconstrained extrapolation and verified derivatives. Reject NaNs, invalid tensors, nonpositive required coefficients, domain holes and inconsistent references. Uncertainty must distinguish sampling error, potential/model error and discretisation error; unavailable uncertainty is explicitly marked, not zero.

## 12. Step 7 — Continuum mathematical model and solver preparation

For an n-component substitutional single-phase solid, use q=n-1 independent composition fields c, with the reference fraction equal to 1-sum(c). In the isothermal, constant-reference-density M1/M2 formulation:

F[c,u] = integral_V { f_hom(c,T) + 1/2 sum_ab grad(c_a)·K_ab(c,T) grad(c_b) + f_el(c,u,T) } dV.

μ_a=δF/δc_a and ∂c_a/∂t=div(sum_b M_ab grad μ_b). Constant isotropic binary K gives μ=f'(c)-K∇²c+δF_el/δc. Composition-dependent K requires its full variational derivative; merely substituting K(c) in the constant-coefficient expression is incorrect. M is symmetric positive semidefinite in the chosen independent basis; transformations of forces and fluxes must preserve dissipation and mass conservation.

With periodic or zero-flux boundaries, isothermal dynamics conserves each component; for impermeable natural boundaries enforce both the appropriate chemical flux and gradient boundary conditions. Use a mixed/split second-order formulation for a fourth-order Cahn–Hilliard equation with the required free-energy derivatives. Enable quasi-static mechanics only when specified and validated. Nonconserved order parameters and phase-specific fields require a separate variational multiphase design.

Linearised binary constant-K, constant-M, chemical-only reference: growth rate R(k)=-M k²(f''+K k²). If f''<0, unstable modes have 0<k<sqrt(-f''/K), fastest k*=sqrt(-f''/(2K)), λ*=2π/k*. For f''>=0 no growing mode in this model. Coherent elastic kernels and multicomponent mobility/gradient matrices modify the dispersion relation. Use this as a verification and parameter-sensitivity test, not a guaranteed experimental wavelength.

Problem specification includes geometry/dimensions, mesh/resolution, time integration and tolerances, temperature, mean composition, phase, initial conditions and perturbation seed/spectrum, boundary conditions, mechanics, requested diagnostics, output/checkpoint frequency, resource limits and material_model_id.

Initial fluctuations shall preserve the requested mean and admissible simplex; record their amplitude, correlation length and mesh dependence. Physical thermal noise is a separate fluctuation-dissipation implementation requiring validation. Do not clip evolving fields silently. Numerical bound violations outside tolerance are a failure or trigger a declared numerical recovery; no unreported mass change.

Domain size must contain multiple predicted wavelengths; mesh must resolve physical interface width and smallest relevant wavelength, not just domain size. Report degrees of freedom, memory/time and resolution estimates. Start with 1D/2D convergence and expand to 3D; perform mesh, time-step, domain-size and initial-seed sensitivity studies.

The MOOSE adapter shall generate deterministic input files with appropriate phase_field and, if needed, solid_mechanics materials/kernels, boundary conditions, nonlinear/linear solver settings, diagnostics and restart settings. Prefer verified existing materials and derivative mechanisms; a custom compiled material is permitted only when required functionality cannot be represented correctly otherwise, with tests and an explicit implementation decision. The adapter must validate solver support for the requested model, not silently simplify it.

Verification before production: PFHub spinodal benchmark 1, stable and unstable Fourier-mode growth, conservation, free-energy decay for deterministic isothermal closed systems (within declared numerical tolerance), equilibrium 1D interface and manufactured or independently computed solutions. Add elasticity verification if enabled, and compare a small independent FiPy/reference case. Verify dimensionless/SI scaling and derivative mapping.

## 13. Step 8 — Production execution and restart

Each run shall reference a unique problem_id, material_model_id, solver executable and exact inputs, plus a separate execution/attempt record. Use shared Scheduler and state services for local or Slurm execution. Resource profiles are site-specific and must not alter the scientific identity except where they change a numerical method or declared reproducibility scope.

Plan memory, MPI decomposition, CPU resources, output volume and checkpoint cadence; measure performance on representative cases before committing expensive allocations. MOOSE MPI execution is the initial production target; GPU solver acceleration is not assumed.

A checkpoint shall be atomic/complete, compatible with its problem, material and solver versions, and recorded with simulation time, state, mesh and output lineage. Resume from the latest **verified** compatible checkpoint with monotonic time and no duplicate outputs; incompatible restarts must fail or be explicitly declared as new simulations. Preserve failed attempts and diagnostics.

Track nonlinear/linear convergence, adaptive steps, energy components, conserved masses, concentration extrema, rejected steps, elapsed resources and output integrity. Numerical recovery may adjust solver controls only within explicit policies and documented error tolerances; changed material physics is never a retry. Stop on budget exhaustion, invalid physics, nonconvergence or user request with explicit status; incomplete runs remain incomplete.

## 14. Step 9 — Microstructure analysis and validation

Analyse composition fields on their actual mesh, using validated volume weighting and coordinate/FFT normalisation. Report:

- composition mean/variance, histograms, phase fraction and phase composition;
- chemical, gradient and elastic free-energy contributions;
- structure factor S(k), directional spectra, low-k growth, peak wavevector, characteristic wavelength with uncertainty and peak resolution;
- interface area/width, morphology, connectivity and anisotropy where appropriate;
- coarsening statistics and time scaling only under the declared kinetic model;
- conservation, numerical convergence, repeated-seed and domain sensitivity;
- comparison with independent atomistic and experimental observations, including material composition, temperature history, coherency, grain boundaries and measurement definitions.

Do not equate a single box-scale Fourier peak with an intrinsic wavelength. Compare early-stage growth and late-stage coarsening separately. For nonuniform meshes, use an explicitly validated resampling/transform procedure, not a naive FFT of flattened field arrays. Preserve analysis settings, sampling time and original outputs. Reports must label inferred versus measured values and physical versus normalised time.

Validation failures shall produce actionable property-gap requests (e.g. insufficient homogeneous curvature evidence, interface discrepancy or vacancy coverage). Requests may inform later Generation/DFT/Training campaigns but shall not automatically alter a promoted potential or material model. Recompute only dependent artifacts when a property changes.

## 15. NEPFlow architecture, state and interfaces

This PDD defines target responsibilities rather than mandating exact file/function names before implementation planning. Follow the architecture PDD and inspect the actual dev branch when implementing.

- Domain: typed immutable composition/phase specifications, property observations, material model, continuum problem and identity definitions; pure scientific computations and unit conversions.
- Infrastructure: atomistic engine adapters, CALPHAD/fit adapter, continuum solver adapter, artifact IO, scheduler and tracked jobs. Existing infrastructure is authoritative; add only genuinely missing capabilities. External parsers shall validate semantic content.
- Stage/campaign: Simulation property campaign and Multiscale coordinator plan dependencies, reconcile tracked work, evaluate gates and publish artifacts. They do not embed engine syntax or scientific formulas.
- Workflow/application: opt-in entrypoint for accepted model, dependency injection, planning, status, resumption and reports. Do not change the default six-stage training workflow or cause implicit execution after validation.
- CLI: explicit plan, run/resume, status and report operations (exact syntax deferred to implementation). Dry-run must show dependency graph, estimated resources and missing capabilities without submission.

Define public typed contracts for atomistic protocol planning/execution and property analysis, thermodynamic evaluation/derivatives, material assembly, continuum problem materialisation, solver results and restart. Backend capabilities must be queryable; never dispatch by chemical symbol. Engine-specific data and commands stay in adapters. Avoid generic dictionary-shaped APIs or monolithic stage methods.

Campaign, property job, attempt, property result, fit/model, problem and solver run identities are distinct. Scientific identity includes accepted potential hash, structures, ensemble/protocol, seed, temperature/composition, analysis method, reference basis, scientific settings and schema/code version. Operational resource choices remain in attempts where scientifically equivalent. State transitions are explicit and persisted; record pending, running, failed, scientifically rejected, accepted, cancelled and budget-exhausted states using the existing state vocabulary or a deliberate extension. Reconcile scheduler state after interruption; avoid duplicate submissions, concurrent publication and reuse of invalid artifacts.

Proposed project artifact namespace (final paths governed by existing path services): multiscale/campaigns/<id>/ for specification and job records; multiscale/properties/<id>/ for raw/parsed property references; multiscale/materials/<id>/ for accepted parameter packages; multiscale/runs/<id>/ for solver inputs/checkpoints/fields; reports/ for derived reports. Store large arrays on configured HPC storage, not in Git or the authoritative state database. The state database records identities, references, statuses and hashes; filesystem manifests support reproducibility, not competing authoritative state.

Config shall be versioned and validated before execution; separate scientific spec, material package and site execution profile. A minimal W–Cr example may declare components [W, Cr], reference W, phase BCC, c_Cr=0.30, T=1000 K, periodic domain, explicit accepted_model_id, thermodynamics source, gradient source, elasticity enabled/disabled, mobility policy and solver. These are proposed fields, not existing CLI or configuration syntax.

## 16. W–Cr reference campaign (example only)

W–Cr is the first scientific test of the chemistry-agnostic implementation. It shall not dictate default material properties or code branches.

- Use the existing binary W–Cr NEP4-ZBL only after the required model/domain acceptance check; its previously used cutoffs (radial 6 Å, angular 5 Å) and BCC initial lattice parameter (~3.165 Å) are potential/example metadata, not general defaults.
- Start with bulk BCC W–30 at.% Cr at 1000 K, with additional composition/temperature points spanning relevant stable and unstable regions. Proposed initial temperature pilot: 600, 1000, 1300 K; expand based on evidence, not fixed chemistry-specific logic.
- Existing GPUMD MC/MD schedule (10 MD steps followed by trial count equal to 1% of atoms) is a pilot protocol; compare independent schedules, size and sampling convergence. The previous 600 K phi difference 0.11645703 and MC kappa 100 are historical starting values, not valid target-composition constants at other temperatures or code revisions.
- Obtain equilibrated homogeneous branches, identify phase-separated windows, compare SGC/VC-SGC and independent references; prove the homogeneous model before making a spinodal prediction.
- Evaluate gradient and coherent strain contributions, including the existing composition-wave generation experience as a starting design; do not reuse short-wave 0 K training structures as finite-T free-energy measurements.
- First run verified chemical-only 1D/2D cases with dimensionless mobility. Introduce elasticity and then physical mobility with independent gates. Use micrometre-scale 3D domains only after resolving physical interface widths and obtaining resource estimates.
- Published W–Cr lamellae of order 200–600 nm motivate the length-scale transition, but reported values may describe different composition, grain-boundary initiation and thermal/coarsening histories. They are not a prescribed fastest-growing wavelength for W–30 at.% Cr. Compare matched conditions and propagate experimental uncertainty; do not tune K solely to reproduce that number.
- Assess Cr magnetic/electronic contributions and potential extrapolation using independent reference evidence. If inadequate, block quantitative claims or revise the potential through its existing training/validation workflow.

Required example outputs: chemical and, when supported, coherent spinodal maps; phase coexistence; thermodynamic/gradient/elastic/mobility provenance and uncertainty; predicted early wavelength and growth regime; field evolution, sensitivity and comparison against smaller GPUMD results and matched experiments.

Prove chemistry independence by running an analytic binary fixture with unrelated symbols and relabelled/reordered species, and, before claiming real cross-chemistry capability, a second supported alloy or material data package. Multicomponent readiness must be verified with synthetic ternary Hessian, simplex and flux tests before a multicomponent production claim.

## 17. Verification, testing and acceptance gates

| Gate | Required evidence |
|---|---|
| G0 model and capability | accepted model identity, valid domain, supported methods, executable and resource preflight |
| G1 atomistic data | correct species, ensemble, units, complete output, independent seeds, sampling and finite-size diagnostics |
| G2 thermodynamics | verified bias sign/normalisation, integration/reference consistency, derivative checks, homogeneous versus equilibrium discrimination, independent curvature/coexistence evidence and uncertainty |
| G3 gradient | positive admissible K, free-energy (not just energy) basis for finite T claims, length/amplitude/elastic checks, independent interface validation |
| G4 elasticity | tensor symmetry, stress convention, stability/reference/eigenstrain checks, matched-boundary verification |
| G5 kinetics | transport mechanism, validated rate/diffusivity conversion, positive mobility, physical-time calibration or explicit dimensionless mode |
| G6 material | complete enabled physics, consistent unit/reference/derivative/schema contracts, hashes and domain restrictions |
| G7 solver | PFHub/reference solutions, mass and energy checks, dispersion, convergence, unit scaling; coupled mechanics checks if enabled |
| G8 production | compatible restart, finite fields, convergence, conservation, complete outputs, resource report |
| G9 scientific claim | independent validation and uncertainty commensurate with intended tier; no unsupported extrapolation |

Specific tolerances shall be declared before validation and justified by observable, discretisation, sample uncertainty and reference precision. Suggested initial numerical test targets (not universal material acceptance thresholds): relative component mass drift <=1e-8 in small deterministic closed reference problems, linear growth and interface width within 2% of converged reference in resolved benchmark cases, no systematic free-energy increase above solver tolerance for deterministic closed isothermal runs. Revise benchmark thresholds explicitly when justified, never after seeing a production result simply to pass it.

Tests mirror source ownership: unit tests for composition/simplex, hashes, units, bias derivatives, integration, covariance, tensor transformations, free-energy/Hessian, mobility and gradient terms; parser fixtures for real and truncated engine outputs; integration tests for planning, typed contracts, failure, retry, state migration, idempotency, artifact publication, restart and dependency invalidation; solver-generated input and synthetic end-to-end tests; external tests for GPUMD, MOOSE, MPI and Slurm tagged and opt-in. Ordinary CI must not require HPC or licensed software. Run existing regression tests and Ruff/appropriate type checks; use real engine smoke tests before merge. Store small fixtures and expected results, not massive output.

## 18. Implementation roadmap and effort

These are approximate person-effort estimates for a researcher using existing frameworks; they exclude unpredictable queue wait and additional DFT/model retraining. Scientific method qualification can extend them substantially. Work packages overlap; they are not additive calendar promises.

| Phase | Deliverable | Difficulty | Indicative effort |
|---|---|---|---|
| A | regression baseline; capability/spec/state/artifact contracts and dependency planning | Medium | 1–2 weeks |
| B | verified GPUMD property jobs, VC-SGC parser and statistics, synthetic solver verification in parallel | Medium–high | 1–3 weeks |
| C | homogeneous free-energy methodology, fit, coexistence/spinodal, uncertainty | High / research | 3–6 weeks or longer |
| D | gradient and interface calibration | High / research | 2–5 weeks |
| E | elasticity/reference volume | Medium | 1–2 weeks |
| F | material assembly, MOOSE adapter, chemical-only W–Cr and coupled verification | Medium | 2–3 weeks |
| G | physical mobility and kinetics | High / research | 3–6+ weeks |
| H | 3D, sensitivity, independent validation and documented merge readiness | High | 3–6 weeks |

A synthetic demonstrator is feasible in roughly 2–4 weeks; a defensible binary chemical model in roughly 2–3 months if data and homogeneous method are sound; quantitative coherent/kinetic work is likely several months (4–6+). Stage C is the principal go/no-go scientific risk. Do not spend production compute or build extensive solver infrastructure to compensate for missing homogeneous thermodynamics. A qualitative assessed-CALPHAD demonstrator can proceed as an explicitly distinct scenario while the NEP-derived model is developed.

## 19. Branch strategy and integration

Create development work on multiscale from dev. The PDD is the master target specification; subsequent focused implementation plans and GitHub issues shall reference its requirements/gates, files and static/external tests after inspecting current code. Use small reviewable commits. Begin with regression tests and correctness blockers, then shared foundations, stage integration, scientific methods and solver integration, then style cleanup, following the established architectural sequence.

Do not merge into dev until the scoped M1 implementation passes all applicable gates and existing workflows remain unchanged by default. Merge by reviewed pull request with state migration/backward compatibility, reproducible setup, explicit optional dependencies, example campaign, verified scientific outputs and documented limits. The publication-quality M2/M3 capabilities need not block the M1 merge if they are explicitly disabled and unclaimed.

Update the Master PDD/README and CLI documentation at integration to describe the opt-in Simulation/Multiscale stage and its artifact relationships. This document does not authorise premature changes to existing training/validation semantics. No solver source forks or parallel MC development without a separate design decision.

## 20. Scientific and software references

The following establish the starting methods and software interfaces; freeze exact releases and verify installed behaviour during implementation.

- GPUMD MC ensembles and bias conventions: https://www.gpumd.org/dev/gpumd/input_parameters/mc.html ; executable and documentation: https://gpumd.org/
- Sadigh et al., scalable parallel MC for alloy precipitation, Phys. Rev. B 85, 184203 (2012): https://doi.org/10.1103/PhysRevB.85.184203
- Sadigh and Erhart, thermodynamic integration across phase boundaries, Phys. Rev. B 86, 134204 (2012): https://doi.org/10.1103/PhysRevB.86.134204
- Cahn and Hilliard, free energy of a nonuniform system, J. Chem. Phys. 28, 258 (1958): https://doi.org/10.1063/1.1744102
- ASE: https://wiki.fysik.dtu.dk/ase/ ; icet/mchammer ensemble tutorial: https://ce-tutorials.materialsmodeling.org/part-3/sgc-vcsgc-simulations.html
- pycalphad: https://pycalphad.org/ ; ESPEI: https://espei.org/
- MOOSE phase-field equations: https://mooseframework.inl.gov/modules/phase_field/Phase_Field_Equations.html ; free-energy materials: https://mooseframework.inl.gov/modules/phase_field/FunctionMaterials/FreeEnergy.html ; mechanics coupling: https://mooseframework.inl.gov/docs/site/modules/phase_field/Mechanics_Coupling.html ; units: https://mooseframework.inl.gov/modules/phase_field/Phase_Field_Model_Units.html
- FiPy Cahn–Hilliard examples: https://pages.nist.gov/fipy/en/latest/generated/examples.cahnHilliard.html
- NIST PFHub spinodal benchmark: https://pages.nist.gov/pfhub/benchmarks/benchmark1.ipynb/
- W–Cr experimental motivation: Spinodally reinforced W–Cr fusion armour (2024), https://doi.org/10.1016/j.apmt.2024.102430 ; verify exact experimental composition and thermal history before quantitative comparison.
- ParaView: https://www.paraview.org/

## 21. Master design principle

The value of this workflow is not the ability to generate visually plausible concentration fields. It is the ability to trace a mesoscale prediction to a validated potential, defensible atomistic measurements, mathematically consistent material parameters, a verified continuum model and explicit uncertainty. Every link in that chain must be independently testable, replaceable and scientifically auditable.
