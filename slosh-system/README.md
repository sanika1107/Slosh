# SLOSH — SLO-aware semantic load shedding for LLM stream operators

SLOSH is a working stream-processing system. Text items flow through a real Apache Kafka topic,
every item is labelled by a fast proxy classifier, and a controller decides in real time which
items are worth sending to a small LLM and which to a large reference LLM (both served locally
by Ollama). For every tumbling window it publishes label counts that are unbiased with respect
to the reference model, a 95% confidence interval for each count, and it does so within a latency
deadline even when the input rate bursts far above what the LLMs can handle. The design follows
the project proposal (sections referenced below as §).

```
replayer ──► Kafka topic ──► Tier 1 proxy (every item) ──► routing policy ──► EDF queues ──► Tier 2 small LLM
                                                                │                         └► Tier 3 reference LLM
                                                                ▼
            results topic ◄── window estimator + CI ◄── tumbling windows (deadline guard)
                                       ▲
            controller (every second): backlog, deadline misses, disagreement stats ──► keep/audit probabilities
```

---

## 1. What runs where

| Module | Role (proposal section) |
|---|---|
| `slosh/replayer.py` | Replays the evaluation pool into Kafka in real time following an arrival process (§8.6) |
| `slosh/workloads.py` | Arrival processes: `steady`, `mmpp` (bursty), `step` (sustained overload), `flash` (burst dominated by one class), `trace` (Azure LLM trace) |
| `slosh/engine.py` | The stream operator: Kafka consumer, Tier 1, routing, priority queues, LLM workers, windows, deadline guard, results topic, logs (§7) |
| `slosh/proxy.py` | Tier 1: hashed n-gram logistic regression, updated online from reference labels |
| `slosh/llm.py` | Tiers 2 and 3: Ollama or OpenAI-compatible servers; label and confidence from token log-probabilities (§8.4) |
| `slosh/policies.py` | SLOSH and the baselines B1–B6 (§8.7) |
| `slosh/controller.py` | Drift-plus-penalty overload controller with closed-form keep and audit probabilities (§8.3) |
| `slosh/estimator.py` | Three-phase design-unbiased window estimator and its variance (§8.2) |
| `slosh/evaluate.py`, `slosh/plots.py` | Scores runs against offline reference labels; per-run and comparison figures (§8.8) |
| `slosh/experiment.py` | Policy × workload × seed grids and ablations |
| `slosh/calibrate.py` | Checks Kafka and both models; measures throughput (sets the workload scale) |
| `slosh/reference.py` | Labels the evaluation pool once with the reference model, for scoring only |
| `slosh/tail.py`, `slosh/send.py` | Read results from Kafka; type your own items into a running engine |
| `slosh/sources/` | Connectors to public streams (Bluesky Jetstream, Wikipedia recent changes): sanitiser, filters, hash sampler, de-duplication (§11 of this README) |
| `slosh/capture.py` | Records a public stream to `data/traces/` and/or publishes it live into Kafka |
| `slosh/trace.py` | Loads recordings; `summary`, `sample`, `verify`, `overlap`, `table` |
| `slosh/live.py` | Live session: engine + capture (+ dashboard) on the real stream |
| `slosh/label.py`, `slosh/agreement.py` | Blind human labelling; annotator agreement, consensus, reference vs humans |
| `slosh/stats.py` | Wilson intervals, Cohen's kappa, block bootstrap, paired window-by-window tests |
| `dashboard/app.py` | Live monitor (Streamlit), with a Compare view of two runs |
| `tests/` | Unit tests (estimator, controller, log-prob parsing, sources, capture, traces, pools, recorded workload, statistics, labelling, evaluation, dashboard), integration tests, and test-only stand-ins (`mock_llm.py`, `fakes.py`) |

The online system never sees ground-truth or reference labels from the dataset. The evaluator
compares each published window against counts computed from reference labels obtained offline.

---

## 2. Set up on a Mac (Apple Silicon)

You need Python 3.10 or newer, Docker Desktop (or Java 17 for the no-Docker option), and
Ollama 0.12 or newer (older versions do not return log-probabilities).

```bash
cd slosh-system
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/get_data.sh                      # AG News CSVs and the Azure arrival trace into data/
```

**Kafka.** With Docker Desktop running:

```bash
docker compose up -d                           # Kafka 3.9.1, KRaft mode, localhost:9092
```

Without Docker (needs `java -version` ≥ 17): `bash scripts/kafka_local.sh` in its own terminal.
Use Kafka 3.9.x; Kafka 4.x removed old protocol versions that some Python clients still use.

**Ollama.** Install it from ollama.com, then let it serve two models side by side with four
parallel requests each. If you use the menu-bar app:

```bash
launchctl setenv OLLAMA_NUM_PARALLEL 4
launchctl setenv OLLAMA_MAX_LOADED_MODELS 2
# quit and reopen the Ollama app so it picks these up
```

or, instead of the app, run `OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=2 ollama serve` in a
terminal. Then pull the models:

```bash
ollama pull qwen2.5:0.5b      # Tier 2, small LLM
ollama pull qwen2.5:3b        # Tier 3, reference LLM
```

With 16 GB of memory you can use `qwen2.5:1.5b` and `qwen2.5:7b` instead; change them in
`configs/mac.yaml`. Any instruction-tuned, non-reasoning model works.

**Optional plumbing check.** `bash scripts/smoke_test.sh` checks Kafka and the whole
pipeline before any model is downloaded. It uses `tests/mock_llm.py`, a test-only stand-in that
answers in Ollama's format. It is not used for any experiment.

---

## 3. First real run (about 30 minutes)

Use `--config configs/mac.yaml` on every command so that all steps share the same settings.

```bash
# 1. Check Kafka and both models, measure their throughput (≈2 min).
python -m slosh.calibrate --config configs/mac.yaml

# 2. Label the evaluation pool once with the reference model, for scoring (≈10 min; resumable).
python -m slosh.reference --config configs/mac.yaml

# 3. One complete run: engine + replayer + evaluation (≈6 min).
python -m slosh.run --config configs/mac.yaml --set policy.name=slosh --set workload.kind=flash
```

Step 1 prints the reference model's capacity in items per second. Workload rates are multiples
of that capacity (`workload.base_rate: 0.6` with a ×4 burst), so every machine is pushed into
the same overload regime.

While a run is going, open two more terminals:

```bash
streamlit run dashboard/app.py     # live charts at http://localhost:8501
python -m slosh.tail               # window results as they are published to Kafka
```

Each run writes to `runs/<name>/`:

| File | Content |
|---|---|
| `items.jsonl` | Every item: proxy label and confidence, stratum, keep/audit decisions and probabilities, LLM labels, latencies |
| `windows.jsonl` | Every window result: estimated counts, variance, 95% interval, proportions, latency, guard use |
| `telemetry.jsonl` | Once per second: arrivals, LLM calls, queue lengths, backlog, price, virtual queue, mean keep/audit rates |
| `summary.json` | Scores: SLO violation rate, latency percentiles, total-variation error vs reference, interval coverage, LLM calls per 1,000 items |
| `window_metrics.csv`, `figures/run_overview.png` | Per-window scores and a four-panel overview figure |

---

## 4. Live demonstration for the evaluator

Two runs on the same burst show the contribution. First the reference model alone, which falls
behind during the burst and publishes late results:

```bash
python -m slosh.run --config configs/mac.yaml --set policy.name=reference_only --set workload.kind=flash --set run.name=demo_reference
```

Then SLOSH on the identical stream (same seed, same items, same arrival times):

```bash
python -m slosh.run --config configs/mac.yaml --set policy.name=slosh --set workload.kind=flash --set run.name=demo_slosh
```

Keep the dashboard open to show the backlog, the keep and audit probabilities falling during the
burst and recovering afterwards, and every window's latency against the deadline. To show that it
is a live stream rather than a replay, start an engine without a replayer and type headlines into it:

```bash
python -m slosh.engine --config configs/mac.yaml --set run.name=live     # terminal 1
python -m slosh.send   --config configs/mac.yaml --run live               # terminal 2: one headline per line
python -m slosh.tail   --config configs/mac.yaml                          # terminal 3: published window results
```

---

## 5. Experiments for the paper

```bash
# Main comparison (§8.7): 7 policies × 3 workloads × 3 seeds = 63 runs (≈6–7 h; resumable).
python -m slosh.experiment --config configs/mac.yaml --name main \
  --policies slosh reference_only static_cascade ocl_style load_adaptive random_shed proxy_only \
  --workloads steady mmpp flash --seeds 1 2 3

# Ablations of SLOSH (§8.7).
python -m slosh.experiment --config configs/mac.yaml --name ablation \
  --variants full no_stratify no_virtual_queue fixed_eligibility fixed_alpha no_guard naive_estimator \
  --workloads mmpp flash --seeds 1 2 3

# Re-score and plot any experiment.
python -m slosh.evaluate runs/main --compare
```

An interrupted grid resumes where it stopped. Results land in `runs/<name>/results.csv`,
`results_by_policy.csv` and `figures/comparison.png`. Run the trace workload with
`--workloads trace`; sensitivity studies vary one setting with `--set`, for example
`--set policy.beta=10` or `--set window.deadline_s=5`.

| Policy | Meaning |
|---|---|
| `slosh` | Proposed method: stratified probabilistic escalation, audits, unbiased estimator with CI, controller, deadline guard |
| `reference_only` (B1) | Every item to the reference model, in arrival order; results wait for all of them |
| `static_cascade` (B2) | Proxy → small LLM if proxy confidence < τ1 → reference if small-LLM confidence < τ2, fixed thresholds |
| `ocl_style` (B3) | The static cascade with the proxy learning online from reference labels (adapts to cost, not load) |
| `load_adaptive` (B4) | Reference while its backlog is small, else small LLM, else proxy; naive counting |
| `random_shed` (B5) | Aurora-style random shedding to the proxy, rate set by feedback on backlog; naive counting |
| `proxy_only` (B6) | Proxy labels only |

---

## 6. Running on a GPU server instead of a Mac

Serve each model with vLLM (or `llama-server` from llama.cpp) and point the tiers at them:

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8001 &
vllm serve Qwen/Qwen2.5-7B-Instruct   --port 8002 --gpu-memory-utilization 0.6 &
python -m slosh.calibrate \
  --set models.tier2.backend=openai --set models.tier2.base_url=http://localhost:8001 --set models.tier2.model=Qwen/Qwen2.5-1.5B-Instruct \
  --set models.tier3.backend=openai --set models.tier3.base_url=http://localhost:8002 --set models.tier3.model=Qwen/Qwen2.5-7B-Instruct
```

Put those settings in a YAML file (like `configs/mac.yaml`) and pass it with `--config`.

---

## 7. Implementation notes

The implementation follows the proposal with four refinements, each of which belongs in the
paper's method section.

1. **Per-stratum decisions.** Instead of a global threshold grid, the controller solves, for each
   stratum (proxy label × confidence bin), the drift-plus-penalty problem for both the keep
   probability π and the audit rate α in closed form, and makes the stratum eligible for
   escalation when that path has the lower cost. A fixed τ1 is available as the
   `fixed_eligibility` ablation; τ2 stays fixed.
2. **Free backlog.** The price of inference work is the backlog in excess of a safe level,
   `P = max(B − B_free, 0) + βZ + γ`, with `B_free = 0.4 × (D − grace − margin)`. Without this the
   controller treats a single in-flight request as overload and wastes the deadline slack. In the
   integration runs with the test-only model stand-in it cut the mean window error from 0.093 to
   0.020 (total variation) with no deadline misses in either case.
3. **Variance floor.** Each window's variance is the larger of the design-based (Horvitz–Thompson)
   estimate and a model-based estimate that uses the controller's pooled per-stratum disagreement
   rates. The design-based estimate alone is unbiased but often zero in small windows: in the unit
   test with 30-item windows its nominal 95% intervals covered only 82% of the time, against 99%
   with the floor. For 400-item windows the design-based intervals alone already cover 94%.
4. **Deadline guard.** Unfinished escalations and audits are cancelled shortly before the deadline,
   and the inclusion probabilities of the finished ones are multiplied by the realized completion
   rate within their stratum (post-stratification). The share of windows that needed the guard is
   reported.

---

## 8. Tests

```bash
python -m pytest -q tests                                          # offline: no Kafka, models or internet
SLOSH_KAFKA=localhost:9092 python -m pytest -q -m integration tests   # needs a running Kafka broker
python -m pytest -q tests/test_capture.py --runslow                # capture soak test (60 s at 1,000 frames/s)
```

The integration tests use the test-only model stand-in and synthetic streams; their numbers are
never results. `docs/coverage.md` maps every requirement of the live-data specification to its test
or acceptance step.

The unit tests replay the sampling design thousands of times on a synthetic window with a
biased proxy. They check that the estimator is unbiased while naive counting is not, that
intervals cover about 95% of the time, and that random cancellation is corrected. They also
check the controller's monotone response to backlog, its floors, the virtual queue, and the
parsing of log-probabilities.

---

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `returned no log-probabilities` | Upgrade Ollama to 0.12 or newer, or use vLLM / llama.cpp server |
| `HTTP 404 ... Is the model pulled?` | `ollama pull <model>` |
| `KafkaConnectionError` | `docker compose up -d` and wait ~10 s; check `docker compose logs kafka` |
| Runs very slow, everything late | Lower `models.tier3.concurrency`, use a smaller reference model, or check that `OLLAMA_NUM_PARALLEL` took effect |
| Reference labelling takes long | Lower `dataset.eval_items` in your config (then rerun `slosh.reference`) |
| Switching models | Rerun `slosh.calibrate` and `slosh.reference`; the cache files are keyed by model name |
| Live-data problems | See §11.7 |

---

## 10. Six-week plan

| Week | Work | Output |
|---|---|---|
| 1 | Set-up on both laptops, calibration, reference labels, first runs of every policy | Working system, first figures |
| 2 | Main comparison grid on AG News (steady, mmpp, flash) | `runs/main/results.csv` |
| 3 | Ablations and sensitivity (β, deadline, window length, model pair) | Ablation tables |
| 4 | Second dataset (TweetEval via `dataset.source=huggingface`) and the trace workload | Generality results |
| 5 | Paper draft in IEEE Access format, figures from `runs/*/figures` | Draft manuscript |
| 6 | Polish, live demo rehearsal, code release | Submission and viva |

---

## 11. Running on live data

SLOSH can consume a genuine public text stream: the **Bluesky Jetstream** (primary) or **Wikipedia
recent changes** (optional replication). The stream is recorded faithfully, recordings are replayed
with their original arrival pattern and texts for fair policy comparisons, SLOSH can run live on the
stream, and everything is scored against the reference model and against human labels. The
estimator, controller and policies are unchanged.

```
public stream ─► slosh.capture (filter, sanitise, thin) ─┬─ live ─► Kafka ─► engine ─► results, run logs
                                                          └─ record ─► data/traces/<name>.jsonl
data/traces ─► replayer (workload.kind=recorded) ─► Kafka ─► engine          (policy comparisons)
data/traces ─► slosh.reference / slosh.label ─► label caches ─► slosh.evaluate (+ paired tests)
```

Use `--config configs/live-bluesky.yaml` with every command below. Before you start, set a real
contact address in `capture.user_agent` (in your config file; required for Wikipedia, good manners
for Bluesky), and read §11.6.

### 11.1 Set-up checks (acceptance A1–A3)

```bash
python -m pytest -q tests                                              # A1: all offline tests pass
docker compose up -d                                                   # Kafka (or: bash scripts/kafka_local.sh)
SLOSH_KAFKA=localhost:9092 python -m pytest -q -m integration tests    # A2: integration tests on real Kafka
bash scripts/smoke_test.sh                                             # A3: AG News regression (needs scripts/get_data.sh)
```

Ollama 0.12+ with `OLLAMA_NUM_PARALLEL=4`, `OLLAMA_MAX_LOADED_MODELS=2`, and `qwen2.5:0.5b`,
`qwen2.5:3b` pulled (§2).

### 11.2 Record the stream (A4–A8)

```bash
# A4: measure the stream for 60 s and get a keep fraction K for about 1.5 items/s
python -m slosh.capture --source bluesky --probe 60 --target-rate 1.5

# A5: the warm-up recording, about 45 minutes
python -m slosh.capture --source bluesky --name bsky-warm --duration-s 2700 --keep-fraction K

# A6: the evaluation recording, four hours, after the warm-up recording (ideally over activity peaks)
python -m slosh.capture --source bluesky --name bsky-eval --duration-s 14400 --keep-fraction K
python -m slosh.trace verify bsky-eval                                  # "no problems"

# A7: check sanitisation by eye, and the privacy audit of A15 (§11.6)
python -m slosh.trace sample bsky-eval -n 20

# A8: rates, gaps and three suggested 600-second excerpts, with a ready-to-paste --excerpts argument
python -m slosh.trace summary bsky-eval --excerpt-length-s 600
```

The capture prints one status line every 10 seconds. `queue_full` must stay at 0. Every
recording gets a meta file with drop counts by reason, gaps, rates and its SHA-256
(`data/traces/<name>.meta.json`). Ctrl+C finalises a recording cleanly. After a crash, the
recording still loads and a `.meta.json.partial` remains.

**Freeze the protocol now** (`docs/protocol_frozen.md`): task labels, guidelines, filters,
`keep_fraction`, excerpt boundaries (S1-E1, S2-E2, S3-E3 below), policies and variants.

### 11.3 Labels (A9–A11)

```bash
# A9: pseudo-label the first 1,500 warm-up items with the reference model, then calibrate
python -m slosh.reference --config configs/live-bluesky.yaml --pool warmup --limit 1500
python -m slosh.calibrate --config configs/live-bluesky.yaml
#     prints ref_capacity; proxy and tier accuracies are null until human labels exist.
#     Set policy.peak_rate_hint in configs/live-bluesky.yaml to about 2.4 x ref_capacity.

# A10: reference labels for the three excerpts (resumable: Ctrl+C and rerun continues)
python -m slosh.reference --config configs/live-bluesky.yaml --excerpt S1-E1 --excerpt S2-E2 --excerpt S3-E3

# A11: blind human labels by both team members, then agreement and adjudication
python -m slosh.label --trace bsky-eval --annotator amritesh -n 300 --seed 11 --excerpt S1-E1 --excerpt S2-E2 --excerpt S3-E3
python -m slosh.label --trace bsky-eval --annotator sanika   -n 300 --seed 11 --excerpt S1-E1 --excerpt S2-E2 --excerpt S3-E3
python -m slosh.agreement --config configs/live-bluesky.yaml --trace bsky-eval --adjudicate
```

The labelling tool shows a content warning, then one post at a time. Type the option letter and
press Enter, or use `s` (skip), `u` (undo), `?` (guidelines, `docs/labelling_guidelines.md`) or
`q` (save and quit). It never shows a model label or a confidence. Both annotators label the
same 300 items, each in their own order. `slosh.agreement` prints the raw agreement with a Wilson
interval, Cohen's kappa, the confusion matrix and the reference model against the human
consensus. It writes the consensus to `data/traces/bsky-eval.human.jsonl` (used as ground truth)
and the statistics to `bsky-eval.agreement.json`. A kappa below 0.6 means the guidelines should
be revised *before* evaluation.

### 11.4 Replay runs and the live demonstration (A12, A13)

```bash
# A12: the same surge excerpt under the reference model alone and under SLOSH
python -m slosh.run --config configs/live-bluesky.yaml --set policy.name=reference_only \
  --set workload.recorded.start_s=S --set workload.recorded.end_s=E --set workload.recorded.label=surge --set run.name=acc_ref
python -m slosh.run --config configs/live-bluesky.yaml --set policy.name=slosh \
  --set workload.recorded.start_s=S --set workload.recorded.end_s=E --set workload.recorded.label=surge --set run.name=acc_slosh
python -m slosh.evaluate runs/acc_ref --overlay runs/acc_slosh       # backlog and latency on shared axes
streamlit run dashboard/app.py                                        # header shows the real model servers; Compare view

# A13: live session on the real stream, recorded so it can be scored afterwards
python -m slosh.live --source bluesky --config configs/live-bluesky.yaml --record bsky-live-1 \
  --duration-s 600 --keep-fraction K --dashboard
python -m slosh.tail --run <live run name>                            # in another terminal
```

A replay starts on a window boundary, so every run of the same excerpt puts the same items into
the same windows. Windows are then compared pairwise across policies (`wk` in
`window_metrics.csv`). `schedule.json` records the excerpt, the speed and `max_send_lag_s`, the
replay fidelity (below 0.05 s on a healthy machine). Each recorded run also draws
`figures/stream_overview.png`, which shows arrivals per second against the measured reference
capacity.

At the end, `slosh.live` prints the run folder and the two commands that score the live run:
`slosh.reference ... --set dataset.trace.eval=bsky-live-1 --excerpt 0-<duration>`, then
`slosh.evaluate runs/<live run>`. Live mode is a demonstration and a validity check. Policies are
compared on replays, because two policies cannot see the same live stream at once without
competing for the same models.

### 11.5 Fault injection, privacy audit and the experiment grid (A14–A17)

```bash
# A14: during a capture (a) turn the network off for 20 s and on again (see docs/deviations.md #3:
#      add --set capture.stall_timeout_s=10 to force a reconnect), (b) kill -9 the capture, (c) Ctrl+C it.
# A15: privacy audit - must print 0 for every file, then read 50 random lines by eye
grep -c -E "did:|https?://|[.]bsky[.]" data/traces/bsky-*.jsonl

# A16: a two-run grid on the surge excerpt (rerunning it skips finished runs)
python -m slosh.experiment --config configs/live-bluesky.yaml --name acc_grid \
  --policies slosh reference_only --excerpts surge=S-E --seeds 1 --det-seeds 1

# A17 / protocol §8.3: print the full grid without running it (44 + 36 runs), then run it
make experiment-live-dry EXCERPTS="surge=S1-E1 typical=S2-E2 quiet=S3-E3 stress=S1-E1@target:1.5"
make experiment-live     EXCERPTS="surge=S1-E1 typical=S2-E2 quiet=S3-E3 stress=S1-E1@target:1.5"
```

`--excerpts` takes `label=START-END`, `label=START-END@SPEED` or `label=START-END@target:X`
(X in `workload.rate_unit`; `@target:1.5` replays the excerpt time-compressed to 1.5 x the reference
capacity). Compression keeps the shape of the bursts but not their absolute scale, and every
report that uses it must say so. `slosh` and `random_shed` use `--seeds`; the deterministic policies
use `--det-seeds`. `evaluate --compare` (run automatically) writes `results.csv`,
`results_by_policy.csv`, `results_by_policy_detail.csv` (mean and standard deviation over seeds)
and `paired_tests.csv`. The paired tests give, for SLOSH against each baseline, the mean
per-window difference with a 95% moving-block bootstrap interval and, for `tv` and `latency_s`,
the Wilcoxon p-value. Windows are autocorrelated and pooled across seeds, so they are not
independent; report the effect sizes and intervals, not p-values alone, and report results that
are unfavourable to SLOSH too.

Make shortcuts: `make probe`, `capture-warm KEEP=K`, `capture-eval KEEP=K`, `trace-summary`,
`reference-warm`, `reference-eval EXCERPTS=...`, `label WHO=<name> EXCERPTS=...`, `agree`,
`live-stream KEEP=K`, `experiment-live EXCERPTS=...`.

### 11.6 Ethics, privacy and terms of use

The data are public posts by people who are not part of this study. These rules are built into
the software and the procedure. They are the team's design decisions, not legal advice: confirm with
the faculty guide whether an ethics or data-protection review is needed, and read the providers'
current terms before capturing.

* **Minimisation (E-1).** Only sanitised text, a language tag and timestamps are stored. Author
  identifiers, record keys, handles, links and post URLs are dropped at the connector. The sampling
  key is used for one hash and then discarded.
* **No re-identification (E-2).** No tool looks up, joins or displays author information. Do not
  try to link a post to a person.
* **No publication of texts (E-3).** Post texts are not quoted in the paper, slides or this README,
  not committed (`data/traces/` is git-ignored), not uploaded to third-party services, and not
  shown on the dashboard. Examples in documents are invented.
* **Local storage and retention (E-4).** Recordings live only on the team's machines under
  `data/traces/`. **Retention rule: delete every `data/traces/*.jsonl` and `*.human*.jsonl` file
  within 30 days after the project has been assessed.** Keep the meta files, the agreement
  statistics, aggregate results and the code.
* **Annotator wellbeing (E-5).** Posts can be offensive or distressing. The labelling tool shows a
  content warning, and you may skip any item and stop at any time.
* **Good citizenship (E-6).** Identify the client with a contact address in `capture.user_agent`.
  Use one connection per source, never run several captures against the same service in
  parallel, and let the back-off work. Respect the providers' rate limits and terms.
* **Honest scope (E-7).** The paper states the platform, language, dates and sampling, that no
  content moderation was applied beyond the filters, and that the results describe this sample.

### 11.7 Troubleshooting (live data)

| Symptom | Fix |
|---|---|
| `no event received from ... within 60 s` (exit status 2) | Check the network with the printed `curl`/`nc` command. Try another Jetstream host: `--set capture.bluesky.hosts=[jetstream1.us-west.bsky.network]` |
| `CERTIFICATE_VERIFY_FAILED` | macOS python.org Python: run `/Applications/Python 3.x/Install Certificates.command`, or `pip install certifi` |
| Blocked network (campus proxy or firewall drops WebSockets) | Try another network or a phone hotspot; check with `curl -sSI https://jetstream2.us-east.bsky.network/` |
| Wrong host or typo in a host | The capture refuses malformed hosts at once; the default four hosts are in `configs/default.yaml` |
| `--keep-fraction is required` | Run `python -m slosh.capture --source bluesky --probe 60 --target-rate 1.5` and use the suggestion |
| Wikipedia refuses to start | Put a real contact address in `capture.user_agent`. On the command line quote it twice: `--set 'capture.user_agent="slosh-research/0.2 (contact: you@uni.example)"'` |
| `queue_full` above 0, or memory pressure while models and capture share the Mac | Lower `--keep-fraction`, close other apps, use smaller models (`qwen2.5:1.5b` as reference), or record first and replay later instead of running live |
| `label the warm-up recording first` | `python -m slosh.reference --config configs/live-bluesky.yaml --pool warmup --limit 1500` |
| `recording ... not found` | Check `dataset.trace.dir` and the names in `dataset.trace.eval` / `warmup` |
| Engine logs `cannot build the arrival schedule ... using V=0.5` in live mode | Set `policy.peak_rate_hint` (about 2.4 x `ref_capacity` from `slosh.calibrate`) |
| `max_send_lag_s` warning above 0.5 s | The machine is overloaded during replay; close other apps and rerun the run |
