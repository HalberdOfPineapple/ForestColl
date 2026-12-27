# Guidance for agents working in this repository

## What this repository is

This is a fork of ForestColl (NSDI 2026, see `notes/papers/26_ForestColl_Throughput-Optimal_Collective_Heterogeneous_Network_Fabrics.pdf`), a tool that computes throughput-optimal AllGather, ReduceScatter and AllReduce schedules for a given network topology. The fork adds a research study: **what changes when the in-switch operations of NVLink SHARP (multimem: multicast store and load-reduce) are part of the schedule optimization**, and how the resulting schedules behave on H100 hardware.

| Path | What it holds | May you change it? |
|---|---|---|
| `pipeline_allgather.py`, `topologies.py`, `to_xml.py`, `parallel/`, `README.md`, `assets/` | Upstream ForestColl as released | No. The study uses it unchanged as the baseline. Put extensions in `experiments/` and import from here |
| `experiments/` | The experiment series: index, shared setup, one directory per experiment with plan, report, scripts and results | Yes, following the rules below |
| `experiments/PLANS.md` | Series index: every plan, its question, its controlled variable, its main result; the series' main findings | Update it whenever a report's answer changes |
| `experiments/00_common_setup.md` | Machine, software, harnesses, words used across the series, metric registry (ids H1…, M1…) | New metrics are added here, never inline in a plan |
| `experiments/common/` | Hardware harness shared by several experiments (`mcmulti.cu`, `run_cases.py`, `analyze_cases.py`) | Yes; experiments call it, they do not copy it |
| `experiments/multimem_optimum/` | The model: hyperarc linear program (`hyperarc_lp.py`, `general_lp.py`), column generation (`colgen.py`, `general_colgen.py`), tree export and drawing, figures, and an HTML presentation under `presentation/` (built by `build.py`) | Yes |
| `third_party/mscclpp/` | Git submodule: the user's MSCCL++ fork (`git@github.com:HalberdOfPineapple/mscclpp.git`, remote `upstream` = microsoft/mscclpp), branch `multimem-synthesis`, based on v0.10.0 plus our patches (NIC registration through `nvidia_peermem`, zero NVLink cluster UUID, standalone `glre` operation). Builds go in `build-$ARCH_TAG-<image>` inside it | Yes, on `multimem-synthesis`. Commit there first, then commit the updated submodule pointer here. Keep each fix a separate commit, so it can go upstream on its own |
| `notes/` | Research plans (`research_plan_v*.md`) and the paper PDF under `notes/papers/` | Research plans yes; the paper no |

Related work lives outside this repository: `~/nccl/experiments` holds the earlier measurement series this study builds on, including the packet cost model for multimem traffic (`~/nccl/experiments/h100x4/nvls/rca/multimem_contention`). Its conventions (`~/nccl/AGENTS.md`, `~/nccl/experiments/CLAUDE.md`) are the origin of the report standard below.

## Working rules

- **Never run `git commit` unless the user manually permits it.** Stage files and suggest a commit message; the user reviews and commits. Do not stage unrelated files. Remotes: `origin` is the user's fork (`git@github.com:HalberdOfPineapple/ForestColl.git`), `upstream` is the original ForestColl. Push only when asked.
- **Know which environment you are in** before running anything, and follow its section under [Environments](#environments). If none matches, ask the user before running GPU work.
- **Never change clocks, power or device settings**, and never stop or disturb a process you did not start. Model computations (everything in `multimem_optimum/`) need no GPU; documentation work never needs one.
- **Record the environment with every result.** The machine, GPUs, software versions and (on a cluster) job id and node names go in `00_common_setup.md` or the report's Setup and session log. Results from different environments go in separate `results/<date>/` directories and are never mixed in one table or curve without saying so.
- **Results are never hand-edited.** Scripts write raw records to `<experiment>/results/<date>/`; figures are generated from them by `make_figures.py`. Binaries, caches and profiler files are ignored by `experiments/.gitignore`.
- **No machine-specific paths in scripts.** Take paths (Python, NCCL build, profiler output) from arguments or environment variables, so the same script runs on every environment.
- **Output keys are an interface.** JSON keys written by a script are read by analysis scripts and old results; do not rename them.
- **Code readability:** names say what they hold (units in time variables), one statement per line, one stage per function, comments explain why.

## Environment-Specific Guidance

### Shared 8 × H100 server (where the series so far was run)

- **GPUs are shared with other users.** Before any GPU work, ask the user which GPUs to use, check them with `nvidia-smi`, and report what you find. If a target GPU is in use, do not touch the process: tell the user who or what is using it and let them decide.
- **Python:** use the conda environment `forestcoll` (`conda activate forestcoll`, interpreter `/root/miniconda3/envs/forestcoll/bin/python`, Python 3.12) for ForestColl, the model in `multimem_optimum/` and MSCCL++. It holds networkx, SciPy with HiGHS, NumPy, matplotlib, mpi4py (built against the system Open MPI), CuPy and cuda-bindings for CUDA 13, and the MSCCL++ Python package from `third_party/mscclpp`. It has no torch: measurements that need torch or NCCL use `/opt/sglang/bin/python`, as the series so far did. Versions of that interpreter are in `experiments/00_common_setup.md`.
- **MSCCL++ build:** `third_party/mscclpp/build-x86_64-host` (CUDA 13.0 in `/usr/local/cuda`, sm_90, tests on), installed into the `forestcoll` prefix. To rebuild, configure with `-DCMAKE_CUDA_ARCHITECTURES=90 -DMSCCLPP_GPU_ARCHS=90 -DMSCCLPP_BYPASS_GPU_CHECK=ON -DMSCCLPP_USE_CUDA=ON -DMSCCLPP_BUILD_TESTS=ON -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX -DPython_EXECUTABLE=$CONDA_PREFIX/bin/python` (without the last flag CMake finds base Miniconda's Python 3.14), then `cmake --build` and `cmake --install`. Install the Python package from the submodule with `SETUPTOOLS_SCM_PRETEND_VERSION=0.10.0 pip install --no-build-isolation .` and the same flags in `CMAKE_ARGS`; the fork has no git tags, so setuptools-scm cannot find the version on its own. The build needs no GPU.
- **Related repository:** `~/nccl` (earlier measurement series and the packet cost model).
- **Profiler output:** Nsight reports go to `/ephemeral/root/nsys/`, outside the repository.
- **Report writing:** before writing, revising or presenting any experiment report, plan, results section, or HTML or slide version of results, read `~/.claude/skills/experiment-report/SKILL.md` (the `experiment-report` skill) and follow it, including its check script under `scripts/`. Where this file's [Standard for experiment plans and reports](#standard-for-experiment-plans-and-reports) is more specific (layout, metric ids, words and symbols, the cost model), this file wins.

### Others

Ask the user for any guidance if none of the above correspond to the current environment.

## Words and symbols

Use these names consistently, in code comments, reports, figures and chat. One name per thing; do not switch to synonyms.

| Symbol or word | Meaning |
|---|---|
| m | Number of servers (or NVLink domains) in a topology. An input |
| n | GPUs per server (per domain) |
| N | All GPUs, N = m · n |
| k | Reserved for ForestColl's number of trees per root, which is a **result** of its optimization, not an input. Never use k for anything else |
| B, b | NVLink and NIC bandwidth per GPU per direction |
| Server | One 8-GPU H100 machine with its own NVSwitch and one NIC per GPU. Do not call it a "box" |
| Domain | GPUs joined by one NVLink switch fabric, where multimem works |
| Team | The GPUs bound to one multicast object |
| Issuer | The GPU that executes a multimem instruction |
| algBW | Payload bytes per GPU ÷ time, in GB/s. Report speeds this way, never as "time per byte" |
| Two-shot | AllReduce where GPU r load-reduces shard r and then multicasts the sum; NCCL's symmetric-memory kernel `AllReduce_RSxLDMC_AGxSTMC`. Not the same as `NCCL_ALGO=NVLS` |
| Hierarchical schedule | Two-shot inside each server, ring across servers on the NIC rails, all stages pipelined |

Older files in `experiments/` (for example `PLANS.md` and `00_common_setup.md`) still use some earlier wording ("box", k for servers, "time per byte", "self-excluding teams", a 1.6 Tb/s NIC case, flat measured coefficients). When you edit such a file, bring it in line with this table and with the cost-model rule below.

## The model: rules that keep its numbers honest

1. **Model results are predictions.** Only one 8-GPU H100 server was available. Every multi-server number comes from the model and must say so. Mark findings **[measured]**, **[model]** or **[paper]**.
2. **One cost model.** "Measured costs" means the packet cost model from `~/nccl` (η = 0.125, α = 0.125, ρ_own = 0.25, ρ_switch = 0.231, r_st = 0.009, r_ld = 0.021; plain NVLink 1.14; NVLink ceiling 420 GB/s raw; NIC at 92% of line rate, an assumption), implemented as `hyperarc_lp.COSTS["measured"]`. Do not introduce a second set of coefficients in a report. "Idealized" means data bytes only at the link rating. Name which of the two applies with every model number.
3. **Where the cost model enters:** only in the per-port capacity constraint of the linear program (Σ arc rate × wire bytes ≤ port ceiling). When explaining a result, say how the costs change that constraint and therefore the trees.
4. **A bound is not an optimum until a constructed schedule meets it.** The max-flow conditions are not exact for multicast hyperarcs in general; column generation or another construction must reach the bound.
5. **Only realistic hardware.** Use NIC rates that exist (400 and 800 Gb/s per GPU). Do not add hypothetical configurations unless the user asks, and then label them as hypothetical in every table and figure.
6. **Show the schedules, not only their speed.** When a report compares schedules, show the trees (`draw_trees.py`) and explain how they run: how the data is split into chunks, which trees run at the same time, which phases are pipelined, and which links each step uses. A step-by-step table is better than a dense drawing.

## Standard for experiment plans and reports

A report is read by someone who did not take part in the work and may not know the background. Every rule below exists because a reader was confused without it.

### Layout

- One directory per experiment, named after what it studies (`multimem_optimum/`, `multicast_teams/`). It holds the numbered plan `NN_<name>.md`, the report `README.md`, scripts, and `results/<date>/`.
- `PLANS.md` and `00_common_setup.md` stay at series level. A new experiment gets a row in `PLANS.md`.

### Plans

- Open with one common question that every sub-experiment answers.
- Sub-experiments are numbered `E<plan>.<n>` and use these headings, in order: **Motivation**, **Configuration**, **Procedure**, **Privileged access** (write "None" when nothing is needed), **Metrics**.
- Configuration is a table of every knob, with the **controlled independent variable in bold**, its values, and what stays fixed.
- Metrics is a table: metric id from `00_common_setup.md`, expected outcome, what it separates. Expectations are hypotheses, never results.
- A plan is written before the run. When a result changes the design, add a dated note to the plan (`2026-12-09: ...`); do not silently rewrite the expectation. A result that contradicts the plan is a finding, not an error.

### Reports (`README.md`)

1. **Open with the question and a one-paragraph answer**, then a table that maps the words the report uses to metric ids in `00_common_setup.md`.
2. **Background for a newcomer.** Before the first result, explain what the reader needs: what the collective does, what the hardware looks like, what multimem is, how the original method works and what was added. Do not assume the reader knows ForestColl or the earlier `~/nccl` series.
3. **Every result section has these sub-headings, in order:**
   - **Motivation**: what situation we are in, what is unknown or could be wrong, and what each possible outcome would mean for the next step. Usually two or three short paragraphs. A single sentence such as "Every later number depends on the program reproducing known results" is not a motivation.
   - **Setup**: a table of every variable, with the **controlled independent variable in bold**, its values, and everything held fixed. Labels carry the full configuration, never only the swept value.
   - **Method**: what was actually run and how, including the cost model and formulas used, and deviations from the plan. The model's assumptions belong here, not in an appendix.
   - **Results**: at least one figure and a table with the exact numbers.
   - **Interpretation**: findings as bullets that start with a bold sentence. Explain *why* the result came out this way (for example, why the trees change when wire costs are added), not only what it is.
4. **Then:** where the model holds, where it is known to be wrong, and what gain to expect in practice; limitations; a session log with accurate UTC times (from file timestamps); a list of files.
5. **The report stands alone.** A reader must not need the plan to understand it. Write it as if the reader sees it for the first time: no "changed from the previous version", "old RQ1", "as before". Change notes go in the chat reply to the user, not in the file.

### Language

- Write for a reader whose first language is not English: short sentences, common words, one name per thing.
- **No coined terms.** Do not invent short labels ("self-excluding teams", "H100 rules", "star", "box"). Describe the thing in plain words. If a label is unavoidable, define it in the same section where it is used, not only in a glossary elsewhere.
- Every number has a unit and says what it is compared with. Speeds are in GB/s (algBW); ratios name both sides ("1.28× ForestColl's optimum").
- Refer to a metric by its name in words; its id may follow once in parentheses, never in a heading or figure title.

### Figures

- Generated by `make_figures.py` from recorded results, saved under `results/<date>/figures/`, embedded in the README.
- One y-axis per chart. Throughput and time axes start at zero with rounded headroom; comparable panels share scales. Small differences go in tables, not in a magnified axis.
- Fixed colours per series across all figures, thin marks, a legend for two or more series, axis labels in words with units.
- Open the rendered image and look at it before you reference it. Check that no figure still shows a quantity the text no longer uses.

### HTML presentations of a report

A presentation (for example `multimem_optimum/presentation/`) is the report plus a primer and illustrations, never a summary of it. Keep motivation, setup with variables, method, results and interpretation for every part, and add more explanation and drawings for newcomers, not fewer words. When the report changes, rebuild the page so the two agree.

### Before you finish an edit

- The question, answer, setup tables, figures, findings in `PLANS.md`, and session log all agree with the newest results.
- Numbers in the text match the saved results files.
- Links and figure paths resolve.
- No stale wording remains (search for removed terms and removed configurations).
- Markdown: one paragraph or list item per line, no hard wrapping.
