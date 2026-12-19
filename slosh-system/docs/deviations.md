# Deviations from the build specification v1.0

Every point where the implementation differs from, or adds to, the specification, with the reason.
No requirement was weakened to make a test pass. No contradiction between the specification and the
delivered repository was found: the repository had exactly the 15 tests, the modules and the
invariants I1–I10 the specification describes. The AG News workflow is unchanged.

## Differences in behaviour

1. **R-SAN-1 link patterns.** The specified patterns are `https?://[^ ]+` and `www.[^ ]+`. The
   implementation uses `\S+` instead of `[^ ]+` so that a link followed by a non-breaking or other
   Unicode space does not swallow the following words. `www.` must start a word (`\bwww\.`), so
   "awww.that" is not a link. It also replaces **scheme-less links with a path**
   (`news.example.com/2026/story`) by `<url>`. Bluesky clients write link text in that form, and
   such links can point to a person's post or profile (E-1). This is strictly more removal than
   specified, and the order of the rules is unchanged.
2. **New key `capture.gap_silence_s` (default 5 s).** A network outage that the TCP connection
   survives produces no disconnect. The stream simply stops and later delivers the missed events
   in a compressed burst. Without this key such an interval would look like a quiet period followed
   by a surge, with no gap recorded. With it, a silence longer than 5 s on an open connection is
   recorded as a gap (`resumed_with_cursor: false`), so `suggest_excerpts` avoids it (D12). Set it
   to 0 to turn it off.
3. **Acceptance step A14(a) and `stall_timeout_s`.** With the default `stall_timeout_s: 30`, a
   20-second network outage that TCP survives may not cause a reconnect, so `reconnects` can stay
   at 0. The outage is then still recorded as a gap by point 2. To exercise the reconnect path in
   A14(a), run the capture with `--set capture.stall_timeout_s=10` or make the outage longer than
   30 s. The default value was not changed because Appendix A fixes it.
4. **`load_config(..., check_files=False)`.** `config.validate` checks, for
   `workload.kind=recorded`, that the named recordings exist (R-TSK-5). The tools that create or
   inspect recordings (`capture`, `trace`, `label`, `agreement`, `tail`) load the configuration
   without that file check. Otherwise `slosh.capture --config configs/live-bluesky.yaml` could not
   record `bsky-warm` before `bsky-eval` exists. Every other check still runs.
5. **Receipt time.** `ts` is the clock reading when the capture's reader task takes the event from
   the adapter (R-DATA-1: "the time at which the connector accepted the event"), made
   non-decreasing with `max(previous, ts)` as R-CAP-4 requires. The specification's sketch writes
   `time.time()` at the moment the line is written. Both are the same when the queue is empty, as
   it is in a healthy run. Under a backlog the receipt time keeps the true arrival pattern.
6. **R-ENG-1 precedence.** `policy.peak_rate_hint` is used when `policy.V` is `auto` (the default).
   A numeric `policy.V` still wins, as before.
7. **R-WLD-4 last bin.** Every 10-second segment's rate is its item count divided by 10 s, including
   a shorter last bin. Dividing by the shorter length would turn a few items in the last half-second
   into a false peak and distort `auto_V`.
8. **R-SAN-4 test tolerance.** At `keep_fraction` 0.01 on 100,000 keys, the ±5% relative tolerance
   (±50 of 1,000 expected) is only about 1.6 binomial standard deviations. Any fixed key set
   therefore fails it about one time in nine, even with a perfect sampler. The first two key sets
   tried missed by chance (1,051 and 1,068 kept). A separate check over 20 independent key sets gave
   z-scores with mean −0.23 and standard deviation 1.00, and 2,000,000 keys gave a kept fraction of
   0.01007, so the sampler has no bias. The test keeps the specified tolerance on a fixed,
   documented key family (`did:plc:<i>/<i>`).
9. **Warm-up selection.** `slosh.reference --pool warmup --limit N` labels the first N warm-up items
   *after* the leakage filter of R-TSK-4 has removed texts that also occur in the evaluation
   recording, so that every labelled item can be used. `--pool warmup` is refused for `csv` and
   `huggingface` sources, whose warm-up items already carry dataset labels and whose cache file
   name has no pool tag (the files would mix ids).
10. **Live evaluation (R-LIV-4).** After a recorded live session, `slosh.live` sets
    `dataset.trace.eval` in the run's `run_config.json` to the recording, because the run's item ids
    are the recording's ids. The original value is kept in `_resolved.engine_trace_eval`.
    `evaluate.py` has no special case. The printed `slosh.reference` command sets the same key.
11. **Labelling keys.** `slosh.label` reads one line per decision (type the key, then Enter) instead
    of raw single keystrokes. This works in every terminal and when input is piped.
12. **Wikipedia language.** `lang` is `"en"` for every wiki whose name starts with `en` (enwiki,
    enwiktionary, ...), not only enwiki.
13. **`capture.user_agent` must be text.** On the command line,
    `--set capture.user_agent=x (contact: y)` is parsed by YAML as a mapping because of the colon.
    The configuration now rejects a non-string user agent and shows the quoting that works.
14. **Agreement definitions.** For more than two annotators, raw agreement counts items on which all
    annotators who labelled the item agree, and kappa is the mean pairwise kappa (R-AGR-1).
    `cohen_kappa` returns 1.0 when both annotators use one and the same label throughout (kappa is
    0/0 there) and NaN when no pair remains.
15. **`ensure_sample`** sorts the drawn ids. The presentation order is the per-annotator shuffle.

16. **D-CLOUD-1: LLMs on Ollama Cloud without log-probabilities (`configs/cloud.yaml`).** Ollama
   Cloud (checked December 2026, native and OpenAI-compatible endpoints, 12 models) returns no
   token log-probabilities, which §8.4 uses for the LLM confidence. With `models.<tier>.logprobs:
   false` the model writes a short answer (`max_tokens: 4`, thinking off); the first option letter in
   it is the label and its confidence is 1.0. Consequences: (a) the small LLM never defers to the
   reference model on low confidence, so the `tau2` step of `slosh`, `static_cascade` and
   `ocl_style` does nothing; (b) temperature scaling of the small LLM is off. The reference model
   only supplies labels, so the reference labels, the audits and therefore the unbiasedness of the
   window estimator are unaffected. The proxy still supplies a calibrated confidence, so routing
   from Tier 1 is unchanged. Results from this configuration are labelled with the cloud model
   names in `run_meta.json` and must be reported as a separate setting, not pooled with local runs.
   The API key is read from `OLLAMA_API_KEY` (environment or the git-ignored `.env`) and is written
   to `run_config.json` as `***`.

## Additions (not required, compatible)

* `schedule.json` gains `start_epoch` and `max_send_lag_s` for every workload, not only `recorded`,
  so `wk` and replay fidelity are available for AG News runs too.
* `evaluate --compare` also writes `results_by_policy_detail.csv` (every RQ1–RQ3 measure, mean and
  standard deviation over seeds, protocol §8.4) and the figures `pareto.png` and `coverage.png`
  (§8.5). `comparison.png` now also shows ablation variants, which it previously omitted.
* `evaluate RUN --overlay OTHER` draws the overlay figure (`plots.plot_overlay`, R-EVL-5).
* `evaluate` fills keys missing from older `run_config.json` files with the defaults, so run folders
  written before this extension still evaluate.
* `trace table NAME...` prints the data table of recordings from their meta files (§8.5).
* Partial meta files carry `"pending"` (events seen but still in the queue), so the counters' identity
  `seen = kept + sum(dropped) + pending` can be checked on a crashed recording. For Wikipedia the
  meta's `filters` also record wiki, namespaces, bots and types.
* `calibrate` reports `accuracy_n`, the number of items each tier accuracy is based on.
* `slosh.reference` flushes after every item and fsyncs every 50, and ignores a line cut short by a
  crash, so it can always be resumed (G6).
* The capture uses certifi's CA bundle when installed (docs/sources.md, "Environment finding").
* Engine: `self.t0` is set before `_choose_V`, so its fallback warning can be logged (R-ENG-3). No
  logic change.
* Dashboard: the environment variables `SLOSH_RUNS_DIR` and `SLOSH_DASHBOARD_REFRESH=0` exist only
  so that the render test can point it at synthetic run folders.
* Makefile: `experiment-live-dry` (A17) and `test-integration`.
* `configs/live-wikipedia.yaml` (optional, R-CFG-3) uses `min_chars: 10` and `min_words: 2`, because
  edit summaries are short. Check these with `--probe` and freeze them before use.
  `docs/labelling_guidelines_wiki_edit_type.md` is a **draft** written by the implementer. The
  specification gives guidelines only for `bluesky_topic`, so the team must review and freeze it
  before any Wikipedia labelling.
