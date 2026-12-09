# Convenience targets. Every target is a thin wrapper around a `python -m slosh.<module>` command
# documented in README.md; pass extra settings with ARGS, e.g.
#   make run ARGS="--set policy.name=reference_only --set workload.kind=flash"
PY ?= python3
ARGS ?=

.PHONY: setup data kafka kafka-stop models doctor calibrate reference run live dashboard tail compare experiment test \
        probe capture-warm capture-eval trace-summary label agree reference-warm reference-eval live-stream \
        experiment-live experiment-live-dry test-integration

setup:            ## create .venv and install dependencies
	$(PY) -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements.txt

data:             ## download AG News and the Azure arrival trace into data/
	bash scripts/get_data.sh

kafka:            ## start Kafka 3.9.1 in Docker
	docker compose up -d

kafka-stop:
	docker compose down -v

models:           ## pull the two default Ollama models
	ollama pull qwen2.5:0.5b && ollama pull qwen2.5:3b

calibrate:        ## check Kafka and both models; measure throughput (writes cache/calibration_*.json)
	$(PY) -m slosh.calibrate $(ARGS)

reference:        ## label the evaluation pool once with the reference model (for scoring only)
	$(PY) -m slosh.reference $(ARGS)

run:              ## one complete run: engine + replayer + evaluation
	$(PY) -m slosh.run $(ARGS)

live:             ## engine without a replayer, for typing items with `python -m slosh.send --run live`
	$(PY) -m slosh.engine --set run.name=live $(ARGS)

dashboard:        ## live monitor in the browser
	streamlit run dashboard/app.py

tail:             ## print window results from the results topic
	$(PY) -m slosh.tail $(ARGS)

experiment:       ## the main comparison grid of the proposal
	$(PY) -m slosh.experiment --name main --policies slosh reference_only static_cascade ocl_style load_adaptive random_shed proxy_only --workloads steady mmpp flash --seeds 1 2 3 $(ARGS)

compare:          ## re-score every run of an experiment, e.g. make compare EXP=runs/main
	$(PY) -m slosh.evaluate $(EXP) --compare

test:             ## unit tests (no Kafka or models needed)
	$(PY) -m pytest -q tests

# ----------------------------------------------------------------------------- real data (README "Running on live data")
# Variables: SOURCE (bluesky | wikipedia), KEEP (keep fraction from `make probe`), TRACE (recording name),
# WHO (annotator), EXCERPTS (as printed by `make trace-summary`), LIVECFG (config file), RECORD, DURATION.
SOURCE ?= bluesky
LIVECFG ?= configs/live-bluesky.yaml
TRACE ?= bsky-eval
RATE ?= 1.5
KEEP ?=
WHO ?=
EXCERPTS ?=
RECORD ?= bsky-live-1
DURATION ?= 600
# --excerpt S-E for every real excerpt (time-compressed specs with @ cover the same items and are skipped)
REF_EXCERPTS = $(foreach e,$(EXCERPTS),$(if $(findstring @,$(e)),,--excerpt $(lastword $(subst =, ,$(e)))))

probe:            ## measure the stream for 60 s and suggest a keep fraction for RATE items/s
	$(PY) -m slosh.capture --source $(SOURCE) --probe 60 --target-rate $(RATE) $(ARGS)

capture-warm:     ## record the 45-minute warm-up recording, e.g. make capture-warm KEEP=0.02
	$(PY) -m slosh.capture --source $(SOURCE) --name bsky-warm --duration-s 2700 --keep-fraction $(KEEP) $(ARGS)

capture-eval:     ## record the 4-hour evaluation recording, e.g. make capture-eval KEEP=0.02
	$(PY) -m slosh.capture --source $(SOURCE) --name bsky-eval --duration-s 14400 --keep-fraction $(KEEP) $(ARGS)

trace-summary:    ## rates, gaps and suggested excerpts of a recording, e.g. make trace-summary TRACE=bsky-eval
	$(PY) -m slosh.trace summary $(TRACE) --excerpt-length-s 600 $(ARGS)

label:            ## blind human labelling, e.g. make label WHO=amritesh EXCERPTS="surge=S-E typical=S-E quiet=S-E"
	$(PY) -m slosh.label --trace $(TRACE) --annotator $(WHO) -n 300 --seed 11 $(REF_EXCERPTS) $(ARGS)

agree:            ## annotator agreement, adjudication and consensus labels
	$(PY) -m slosh.agreement --config $(LIVECFG) --trace $(TRACE) --adjudicate $(ARGS)

reference-warm:   ## label the first 1,500 warm-up items with the reference model (warm-starts the proxy)
	$(PY) -m slosh.reference --config $(LIVECFG) --pool warmup --limit 1500 $(ARGS)

reference-eval:   ## label the evaluation excerpts with the reference model, e.g. make reference-eval EXCERPTS="surge=S-E ..."
	$(PY) -m slosh.reference --config $(LIVECFG) $(REF_EXCERPTS) $(ARGS)

live-stream:      ## live session on the real stream, e.g. make live-stream KEEP=0.02 RECORD=bsky-live-1 DURATION=600
	$(PY) -m slosh.live --source $(SOURCE) --config $(LIVECFG) --record $(RECORD) --duration-s $(DURATION) --keep-fraction $(KEEP) --dashboard $(ARGS)

experiment-live:  ## the real-data grid of protocol §8.3 (44 + 36 runs), e.g. make experiment-live EXCERPTS="surge=S-E typical=S-E quiet=S-E stress=S-E@target:1.5"
	$(PY) -m slosh.experiment --config $(LIVECFG) --name live_main --policies slosh reference_only static_cascade ocl_style load_adaptive random_shed proxy_only --excerpts $(EXCERPTS) --seeds 1 2 3 --det-seeds 1 $(ARGS)
	$(PY) -m slosh.experiment --config $(LIVECFG) --name live_ablation --variants no_stratify no_virtual_queue fixed_eligibility fixed_alpha no_guard naive_estimator --excerpts $(filter surge=% stress=%,$(EXCERPTS)) --seeds 1 2 3 --det-seeds 1 $(ARGS)

experiment-live-dry: ## print the planned runs of experiment-live without running anything
	$(PY) -m slosh.experiment --config $(LIVECFG) --name live_main --policies slosh reference_only static_cascade ocl_style load_adaptive random_shed proxy_only --excerpts $(EXCERPTS) --seeds 1 2 3 --det-seeds 1 --dry-run
	$(PY) -m slosh.experiment --config $(LIVECFG) --name live_ablation --variants no_stratify no_virtual_queue fixed_eligibility fixed_alpha no_guard naive_estimator --excerpts $(filter surge=% stress=%,$(EXCERPTS)) --seeds 1 2 3 --det-seeds 1 --dry-run

test-integration: ## integration tests against a running Kafka broker (test-only model stand-in)
	SLOSH_KAFKA=localhost:9092 $(PY) -m pytest -q -m integration tests
