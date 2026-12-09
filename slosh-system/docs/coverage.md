# Requirement coverage

Every requirement of the live-data build specification v1.0, with the automated test that covers
it or, where it cannot be tested offline, the acceptance step of Section 7. Test functions cite
their identifiers in their docstrings. "(int)" marks integration tests (they need `SLOSH_KAFKA`),
"(slow)" the soak test (`--runslow`). All automated tests use test-only fakes (G1).

## Ground rules, invariants, tests

| Id | Covered by |
|---|---|
| G1 | `tests/mock_llm.py` and `tests/fakes.py` are test-only (docstrings); real stack only in A4–A17 |
| G2 | Code review: estimator, controller, policies, proxy unchanged; llm.py only R-TSK-6; the 15 original tests unchanged (A1) |
| G3 | `test_config.py::test_existing_configs_unchanged`, `test_unknown_key_still_rejected`; A3 smoke test |
| G4 | `test_integration_replay.py` (int) message schema from the replayer; `test_integration_live.py` (int); code: capture publishes text and timing only |
| G5 | `test_sanitise.py::test_no_output_contains_the_original_identifier`, `test_capture.py::test_record_trace_and_meta`; A15 |
| G6 | `test_capture.py::test_kill_9_leaves_loadable_trace`; `test_reference.py::test_load_reference_tolerates_a_truncated_line`; `test_labelling.py::test_resume_after_quit_and_last_line_wins`; `test_recorded_schedule.py::test_independent_of_seed_and_repeatable`; A10, A16 |
| G7 | Code review (asyncio, aiohttp only, `python -m slosh.<tool>` with `add_common_args`) |
| G8 | Message tests: `test_config.py::test_validation_rules`, `test_tasks_trace.py::test_require_trace_messages`, `test_capture.py::test_validation_messages`, `test_no_event_timeout_exits_2` |
| I1 | `test_integration_replay.py` (int): late_items 0, window counts match offsets |
| I2, I3 | `test_engine_hint.py::test_engine_without_replayer_runs_until_signal` (int, item_id -1) |
| I4 | `test_recorded_schedule.py::test_engine_and_replayer_build_the_same_schedule` |
| I5 | Code: reference/human labels read only by `evaluate`, `reference`, `agreement`, pools (offline) |
| I6, I7 | `test_integration_replay.py` (int), `test_integration_live.py` (int) |
| I8 | `test_tasks_trace.py::test_new_tasks_exact_labels_and_letters` |
| I9 | `test_experiment.py::test_seed_split_between_randomised_and_deterministic_arms` |
| I10 | `test_tasks_trace.py::test_eval_pool_order_cleaning_and_labels` (no shuffling, no pool cache) |
| T-1 | `python -m pytest -q tests` offline (A1) |
| T-2 | `tests/fakes.py`, `tests/mock_llm.py` docstrings |
| T-3 | `tests/conftest.py` (skips integration without SLOSH_KAFKA) |
| T-4 | This file; docstrings of every test |
| T-5 | A3 (`bash scripts/smoke_test.sh`) |

## Data contracts and sanitisation

| Id | Covered by |
|---|---|
| R-DATA-1 | `test_capture.py::test_record_trace_and_meta`, `test_ts_never_decreases_when_clock_steps_back` |
| R-DATA-2 | `test_sanitise.py::test_no_output_contains_the_original_identifier`, `test_capture.py::test_record_trace_and_meta`; A7, A15 |
| R-DATA-3 | `test_trace.py::test_truncated_last_line_skipped_with_warning`, `test_capture.py::test_kill_9_leaves_loadable_trace` |
| R-DATA-4 | `test_pipeline.py::test_invariant_after_10000_random_events`, `test_capture.py::test_record_trace_and_meta`, `test_sigint_finalises` |
| R-DATA-5 | `test_integration_live.py` (int), `test_integration_replay.py` (int) |
| R-DATA-6 | `test_integration_replay.py` (int) |
| R-DATA-7 | `test_tasks_trace.py::test_reference_path_per_trace` |
| R-SAN-1 | `test_sanitise.py` (urls, email, did, mentions, controls, NFC, whitespace, truncation, idempotence) |
| R-SAN-2 | `test_sanitise.py::test_wikipedia_ips_and_user_links` |
| R-SAN-3 | `test_pipeline.py::test_each_reason_fires_alone`, `test_filter_order` |
| R-SAN-4 | `test_pipeline.py::test_sampler_is_deterministic_across_processes`, `test_kept_fraction_matches_target` |

## Sources and capture

| Id | Covered by |
|---|---|
| R-SRC-1 | `test_pipeline.py` |
| R-SRC-2 | `test_pipeline.py::test_dedupe_window_is_bounded`, `test_duplicates_only_after_other_filters`; `test_bluesky.py::test_reconnect_uses_cursor_and_overlap_is_deduplicated` |
| R-SRC-3 | `test_bluesky.py`, `test_wikipedia.py` (adapters built on a local fake server) |
| R-SRC-4 | `test_bluesky.py::test_stall_watchdog_reconnects`, `test_backoff_grows_caps_jitters_and_resets`, `test_adapter_backoff_sequence_and_reset_after_60s_streaming`, `test_config_errors_raise_at_once`, `test_network_errors_never_raise`; A14 |
| R-BSKY-1 | `test_bluesky.py::test_parses_posts_and_ignores_everything_else` (URL, headers, no compression), `test_host_rotation_after_three_failures` |
| R-BSKY-2 | `test_bluesky.py::test_parses_posts_and_ignores_everything_else`, `test_language_matching_en_us` |
| R-BSKY-3 | `test_bluesky.py::test_reconnect_uses_cursor_and_overlap_is_deduplicated`, `test_cursor_formula_exact` |
| R-BSKY-4 | M0, `docs/sources.md`; A4 |
| R-WIKI-1 | `test_wikipedia.py::test_last_event_id_sent_on_reconnect`, `test_refuses_placeholder_user_agent`, `test_filters_and_fields` (headers) |
| R-WIKI-2 | `test_wikipedia.py::test_sse_parser_every_cut_position`, `test_sse_crlf_and_cr_line_ends`, `test_sse_multiline_data_comments_and_fields` |
| R-WIKI-3 | `test_wikipedia.py::test_filters_and_fields`, `test_bots_included_when_configured` |
| R-WIKI-4 | M0, `docs/sources.md` |
| R-CAP-1 | `test_capture.py::test_cli_missing_keep_fraction`, `test_kill_9...`, `test_sigint_finalises` (CLI flags) |
| R-CAP-2 | `test_capture.py::test_validation_messages`, `test_refuses_to_overwrite` |
| R-CAP-3 | `test_capture.py::test_record_trace_and_meta` (queue_full 0), soak (slow) |
| R-CAP-4 | `test_capture.py::test_record_trace_and_meta`, `test_ts_never_decreases_when_clock_steps_back`, `test_kill_9_leaves_loadable_trace`, `test_sigint_finalises` |
| R-CAP-5 | `test_integration_live.py::test_live_session_with_recording_and_duration` (int) |
| R-CAP-6 | `test_integration_live.py::test_live_session_with_recording_and_duration` (int: engine ends by itself after EOS) |
| R-CAP-7 | `test_capture.py::test_probe_suggests_fraction`; A4 |
| R-CAP-8 | `test_capture.py::test_no_event_timeout_exits_2`; status lines in A5 |
| R-CAP-9 | `test_capture.py::test_sigint_finalises`; A14(c) |
| R-CAP-10 | `test_capture.py::test_soak_1000_frames_per_second` (slow) |
| R-CAP-11 | `test_capture.py::test_record_trace_and_meta` |

## Traces, tasks, workload, replay, engine

| Id | Covered by |
|---|---|
| R-TRC-1 | `test_trace.py` (truncated line, meta fallbacks, ids, ts, hash) |
| R-TRC-2 | `test_trace.py::test_suggest_excerpts_picks_surge_median_quiet`, `test_suggest_excerpts_skips_gaps` |
| R-TRC-3 | `test_trace.py::test_summary_warnings` (summary output); A6–A8 (verify, sample, summary on the real recording) |
| R-TRC-4 | `test_trace.py::test_summary_warnings` |
| R-TSK-1 | `test_tasks_trace.py::test_hf_fields_optional_and_existing_tasks_unchanged` |
| R-TSK-2 | `test_tasks_trace.py::test_new_tasks_exact_labels_and_letters` |
| R-TSK-3 | `test_tasks_trace.py::test_eval_pool_order_cleaning_and_labels` |
| R-TSK-4 | `test_tasks_trace.py::test_warmup_pool_pseudo_labels_and_leakage`, `test_warmup_pool_too_small` |
| R-TSK-5 | `test_tasks_trace.py::test_require_trace_messages`; `test_config.py::test_live_bluesky_yaml_loads` |
| R-TSK-6 | `test_integration_replay.py` (int: engine health check with the bluesky_topic sample); A9 |
| R-TSK-7 | `test_tasks_trace.py::test_reference_path_per_trace` |
| R-WLD-1 | `test_config.py::test_defaults_load_with_every_new_key`, `test_recorded_schedule.py` |
| R-WLD-2 | `test_recorded_schedule.py::test_pairing_text_at_replay_time_is_recorded_text`, `test_excerpt_bounds_and_quiet_start`, `test_missing_id_raises` |
| R-WLD-3 | `test_recorded_schedule.py::test_speed_two_halves_offsets_doubles_rates`, `test_target_mean_rate`, `test_speed_and_target_together_is_an_error` |
| R-WLD-4 | `test_recorded_schedule.py::test_peak_rate_is_max_10s_bin` |
| R-WLD-5 | `test_recorded_schedule.py::test_independent_of_seed_and_repeatable` |
| R-WLD-6 | `test_recorded_schedule.py::test_works_without_calibration` |
| R-WLD-7 | `test_tasks_trace.py::test_flash_rejected_for_trace_source` |
| R-REP-1 | `test_integration_replay.py` (int: start_epoch divisible by T, window counts) |
| R-REP-2 | `test_integration_replay.py` (int: max_send_lag_s < 0.25, schedule keys) |
| R-REP-3 | `test_integration_replay.py` (int); code review |
| R-ENG-1 | `test_engine_hint.py::test_hint_sets_V_without_building_a_schedule`; `test_integration_live.py` (int, V_note) |
| R-ENG-2 | `test_integration_replay.py` (int: base_urls, dataset_source, workload_kind, trace) |
| R-ENG-3 | `test_engine_hint.py::test_fallback_warning_when_no_schedule`, `test_engine_without_replayer_runs_until_signal` (int) |

## Labels, calibration, evaluation, statistics

| Id | Covered by |
|---|---|
| R-REF-1 | `test_reference.py::test_parse_excerpt`, `test_select_warmup_pool`; A9, A10 |
| R-REF-2 | `test_tasks_trace.py::test_reference_path_per_trace`; `test_evaluate_trace.py` (evaluate reads the trace cache) |
| R-REF-3 | `test_reference.py::test_select_items_with_excerpts_and_limit`, `test_load_reference_tolerates_a_truncated_line`; `test_integration_replay.py` (int, labels the pool); A10 (interrupt and resume on the real model) |
| R-REF-4 | Code review (same `LLMClient` call, temperature 1.0, tier-3 concurrency); A10 |
| R-CAL-1 | `test_reference.py::test_throughput_sample`; `test_integration_replay.py::test_calibrate_on_trace_pool_reports_null_accuracies` (int); A9 |
| R-EVL-1 | `test_evaluate_trace.py::test_summary_and_window_metrics` (item_accuracy_gt on human labels only) |
| R-EVL-2 | `test_evaluate_trace.py::test_summary_and_window_metrics`, `test_default_workload_label_and_missing_schedule` |
| R-EVL-3 | `test_evaluate_trace.py::test_summary_and_window_metrics`, `test_default_workload_label_and_missing_schedule` |
| R-EVL-4 | `test_evaluate_trace.py::test_compare_writes_paired_tests`; A16 |
| R-EVL-5 | `test_evaluate_trace.py::test_summary_and_window_metrics` (stream_overview.png), `test_overlay_figure`; A12 |
| R-STA-1 | `test_labelling.py::test_cohen_kappa_known_tables`, `test_wilson_interval_known_values` |
| R-STA-2 | `test_stats.py::test_bootstrap_*` |
| R-STA-3 | `test_stats.py::test_paired_*`, `test_wilcoxon_needs_ten_nonzero_differences_and_late_gets_interval_only` |
| R-LAB-1 | `test_labelling.py::test_sample_drawn_once_and_reused` |
| R-LAB-2 | `test_labelling.py::test_order_differs_per_annotator_sample_identical`, `test_no_model_output_is_shown`, `test_undo_and_skip_semantics`; A11 |
| R-LAB-3 | `test_labelling.py::test_resume_after_quit_and_last_line_wins`, `test_undo_and_skip_semantics` |
| R-LAB-4 | `test_labelling.py::test_no_model_output_is_shown` (`?` shows `docs/labelling_guidelines.md`); freezing: `docs/protocol_frozen.md` |
| R-AGR-1 | `test_labelling.py::test_statistics_report_and_kappa_warning` |
| R-AGR-2 | `test_labelling.py::test_consensus_and_adjudication` |
| R-AGR-3 | `test_labelling.py::test_statistics_report_and_kappa_warning` |
| R-AGR-4 | `test_labelling.py::test_statistics_report_and_kappa_warning` |

## Live, experiments, dashboard, configuration, operations

| Id | Covered by |
|---|---|
| R-LIV-1 | `test_integration_live.py::test_live_session_with_recording_and_duration` (int); A13 |
| R-LIV-2 | `test_integration_live.py::test_live_stops_cleanly_on_sigint` (int), `test_live_session_with_recording_and_duration` (printed commands) |
| R-LIV-3 | `test_config.py::test_live_bluesky_yaml_loads` (peak_rate_hint 6.0); warning printed by `slosh.live` when unset; A13 |
| R-LIV-4 | `test_integration_live.py::test_live_session_with_recording_and_duration` (int: evaluate on the recording); `test_evaluate_trace.py::test_default_workload_label_and_missing_schedule` (wk NaN) |
| R-EXP-1 | `test_experiment.py::test_excerpt_grammar_*`, `test_excerpt_overrides`, `test_dry_run_names_and_workloads_ignored` |
| R-EXP-2 | `test_experiment.py::test_seed_split_between_randomised_and_deterministic_arms`, `test_full_protocol_grid_counts` |
| R-EXP-3 | `test_experiment.py::test_dry_run_names_and_workloads_ignored`; A17 |
| R-EXP-4 | `test_experiment.py::test_default_det_seeds_keeps_old_grid`; A16 (re-running skips both runs) |
| R-DSH-1 | `test_dashboard.py::test_dashboard_renders` (model names, base URLs, live/replay) |
| R-DSH-2 | `test_dashboard.py::test_dashboard_renders` (Compare section); A12 |
| R-DSH-3 | `test_dashboard.py::test_dashboard_renders` (replay, live, AG News, in progress) |
| R-DSH-4 | `slosh.tail --run NAME` (MAY); A13 |
| R-CFG-1 | `test_config.py::test_defaults_load_with_every_new_key` |
| R-CFG-2 | `test_config.py::test_validation_rules`, `test_recorded_validation_rules` |
| R-CFG-3 | `test_config.py::test_live_bluesky_yaml_loads` |
| R-OPS-1 | `.gitignore` (`data/traces/*`, `!data/traces/.gitkeep`); A15 |
| R-OPS-2 | `requirements.txt`, `pyproject.toml` (scipy, markers); A1 |
| R-OPS-3 | `Makefile` targets; A17 (`make experiment-live-dry`) |
| R-OPS-4 | README §11; `docs/sources.md`, `docs/labelling_guidelines.md`, `docs/deviations.md` |

## Ethics

| Id | Covered by |
|---|---|
| E-1 | `test_sanitise.py`, `test_capture.py::test_record_trace_and_meta` (no identifiers stored); A15 |
| E-2 | Code review: no tool reads author fields beyond the sampling key; README §11.6 |
| E-3 | `.gitignore`; `test_dashboard.py` (no texts shown); `test_labelling.py::test_statistics_report_and_kappa_warning` (agreement.json without texts) |
| E-4 | README §11.6 retention rule |
| E-5 | `test_labelling.py::test_no_model_output_is_shown` (content warning), skip and quit keys |
| E-6 | `test_wikipedia.py::test_refuses_placeholder_user_agent`; back-off tests; README §11.6 |
| E-7 | README §11.6; meta files record platform, language filter, dates and sampling |
