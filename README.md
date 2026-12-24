# ZEUS 6.1 · Adaptive tutoring and learner simulation

**Taha Souhail Haddaoui** · Master’s project · Automation and Industrial Computing · USTO-MB

How should a tutor choose the next cognitive task? ZEUS tracks a learner’s progress and uses that state to select a level of difficulty. The archived simulations expose a useful trade-off. Across five seeds, one fixed policy had the highest checkpoint pass rate, while another had the highest simulated mastery gain.

[Transition policy](src/bloom_policy_6_1.py#L147) · [Learner model](src/knowledge_tracing_6_1.py#L52) · [Synthetic benchmark](src/sle_runner_6_1.py#L1086) · [Recorded results](results/)

![Original ZEUS diagram showing the sequence of one tutoring turn from input through assessment, planning, response and knowledge tracing](figures/end%20to%20end%20tutor%20turn%20sequence.png)

*This diagram shows the full thesis prototype. The repository focuses on the policy, learner model and simulation code. The interactive server, language model, course library and personal profiles are outside this release.*

## What the recorded runs show

The archived simulated learner environment compares five approaches. Each method has 1,000 simulated trajectories per seed, with 80 turns per trajectory. The table shows the mean checkpoint pass rate recorded in each original CSV. Each heading opens the corresponding file.

| Policy | [Seed 0](results/zeus_paper1_seed0/main_table.csv) | [Seed 1](results/zeus_paper1_seed1/main_table.csv) | [Seed 2](results/zeus_paper1_seed2/main_table.csv) | [Seed 3](results/zeus_paper1_seed3/main_table.csv) | [Seed 4](results/zeus_paper1_seed4/main_table.csv) |
|---|---:|---:|---:|---:|---:|
| Fixed low | 39.495% | 38.060% | 38.790% | 38.785% | 37.445% |
| Fixed high | **41.225%** | **41.250%** | **40.400%** | **40.860%** | **39.235%** |
| Mastery threshold | 34.735% | 33.845% | 34.055% | 34.100% | 32.860% |
| Uniform bandit | 26.450% | 28.730% | 26.210% | 26.190% | 25.535% |
| BloomBandit | 33.645% | 33.675% | 32.475% | 33.225% | 32.260% |

**The choice of metric changes the ranking.** For seed 0, fixed high achieved 41.225% checkpoint passes and 0.01871 simulated mastery gain per ten turns. Fixed low achieved 39.495% and 0.02650 respectively. The adaptive bandit beat the uniform bandit on checkpoint passes in all five batches, but both fixed policies scored higher.

The simulator defines how difficulty, prior mastery and other state variables influence [checkpoint outcomes](src/sle_runner_6_1.py#L502-L522). The results describe those assumptions. They provide no estimate of learning gains for students.

<details>
<summary><strong>Follow a result from the summary to individual trajectories</strong></summary>

Open the [seed 0 main table](results/zeus_paper1_seed0/main_table.csv) and find the row with method key `bloom_bandit`. Its [raw JSON](results/zeus_paper1_seed0/raw/main_bloom_bandit.json) includes the simulation configuration, curriculum graph, method, summary, trajectory records and selected turns.

The [fixed-high file](results/zeus_paper1_seed0/raw/main_bloom_fixed_high.json) has the same layout. Compare the `checkpoint_pass_rate` and `delta_m_per_10` fields within `trajectory_rows`. The accompanying CSVs preserve [ablation](results/zeus_paper1_seed0/ablation_table.csv), [sensitivity](results/zeus_paper1_seed0/sensitivity_table.csv) and [convergence](results/zeus_paper1_seed0/convergence.csv) exports. Raw JSON files are included for the main comparison only.

</details>

## Where the decisions happen

| Research question | Original source |
|---|---|
| How does the policy weigh a task level against the transition from the previous level? | [BanditBloomPolicy](src/bloom_policy_6_1.py#L147) and [BloomBanditAgent](src/sle_runner_6_1.py#L801) |
| What information does the learner model retain? | [ConceptTraceState](src/knowledge_tracing_6_1.py#L24) and [KnowledgeTracer61](src/knowledge_tracing_6_1.py#L52) |
| How can a proposed sequence advance or be reconsidered? | [Sequence planner](src/bloom_sequence_planner_6_1.py#L93) and [executor](src/bloom_sequence_planner_6_1.py#L266) |
| How are methods compared under a simulated curriculum? | [Main comparison](src/paper_eval_zeus1.py#L113) and [environment](src/sle_runner_6_1.py#L1086) |

## Two evaluation paths

The original scripts use local imports. Keep the contents of [src](src/) together and use Python 3.10 or newer. Both entry points expose their original options with `--help`. Use a fresh output directory for new runs and preserve the saved [results](results/).

**1. Historical simulated learner environment.** The [table exporter](src/paper_eval_zeus1.py) uses [sle_runner_6_1.py](src/sle_runner_6_1.py). It needs PyTorch because the runner imports the decision module. The `main` task selects the five policies above. The trajectory, turn and seed options determine the run size.

The stored records and current source have different defaults. For example, the [archived seed 0 configuration](results/zeus_paper1_seed0/raw/main_bloom_bandit.json) uses an exploration parameter of 0.29 and transition weight of 0.60. The [current configuration](src/sle_runner_6_1.py#L105-L133) uses 0.18 and 0.40. The archived numbers should be read directly from the supplied results. Running today’s defaults may produce different values.

**2. Standalone sequencing experiment.** The [second evaluator](src/eval_bloombandit_paper.py) uses the Python standard library and the included policy, contracts and reward modules. It has its own [selector](src/eval_bloombandit_paper.py#L333) and [episode loop](src/eval_bloombandit_paper.py#L987). Its output is separate from the historical tables above.

For this second evaluator, choose an explicit population such as `fast`, or choose `all` to run the four defined populations. The default `mixed` setting samples a [specific population for each episode](src/eval_bloombandit_paper.py#L579-L584). The [summary filter](src/eval_bloombandit_paper.py#L1222-L1229) can then return an empty group for the requested label. Check episode counts before interpreting any aggregate.

## Other components of the thesis

The [architecture overview](figures/high%20level%20architecture.png), [decision flow](figures/Runtime%20Organigram%20%28Decision%20Authority%29.png) and [persistence diagram](figures/persistance%20model.png) show how the surrounding system connects. Two additional research components are included for code inspection.

- The [Gaussian process models](src/gp_models_6_1.py) and [policy](src/gp_policy_6_1.py) use PyTorch and GPyTorch to model uncertain outcomes.
- The [video feature module](src/lyssa_6_1.py) includes a [running baseline](src/lyssa_6_1.py#L368) and an optional webcam demonstration using NumPy, OpenCV and MediaPipe. No camera data is included or needed for the synthetic benchmarks.

I designed and integrated the tutoring prototype and performed its functional testing. Development included AI assistance, including simulator code. The original application was tested by its developer. No human-study results or validated cognitive-state measurements are claimed here.
