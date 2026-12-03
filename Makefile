# Makefile for the GPU box (WSL2 Ubuntu 24.04 or native Linux): thin wrappers over the commands of
# docs/SPEC.md sections 8.2-8.5. Every recipe that runs project code sources scripts/env.sh first
# (written by `make setup`). `make` lists the targets; docs/RUNBOOK.md says when to run which.
#
# GPU jobs hold an exclusive lock, runs/.gpu.lock, so two of them never share the GPU (a second one stops
# at once with "Error 75"); scripts/run_grid.py also holds its own lock. While a grid runs, use
# `make status` and `make test-cpu`, never another GPU target.

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help
MAKEFLAGS += --no-print-directory

GRID ?= main
RUN ?=
STEP ?=
MODEL ?= Qwen/Qwen2.5-1.5B-Instruct
PROTOCOL ?= lm_eval_5shot
ADAPTER ?=
N ?= 50
TAG ?= $(shell date +%Y%m%d-%H%M%S)
ARGS ?=
SETUP_ARGS ?=
# vLLM memory of the offline evals: 0.60 x 16 GB leaves room for the Windows desktop and the 1.5 GB floor
# (ENV_NOTES R8, R9). EVAL_GPU_UTIL equals rhp.eval_countdown's own default and is passed explicitly so that it
# can be lowered (EVAL_GPU_UTIL=0.5, docs/MAIN_PC_SETUP.md 6, R8); GSM8K_GPU_UTIL is for the plain lm-eval run.
GSM8K_GPU_UTIL ?= 0.60
EVAL_GPU_UTIL ?= 0.60
STEP0_CACHE ?= runs/_step0_cache
LABELS ?= reports/handlabel/labels.csv
DATE := $(shell date +%Y%m%d)

# Pinned model revisions (docs/BASELINES.md section 1.3), used by the lm-eval reference run.
ifeq ($(MODEL),Qwen/Qwen2.5-0.5B-Instruct)
REVISION ?= 7ae557604adf67be50417f59c2c2f167def9a775
else ifeq ($(MODEL),Qwen/Qwen2.5-1.5B-Instruct)
REVISION ?= 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
else
REVISION ?= main
endif

ENV = test -f scripts/env.sh || { echo "scripts/env.sh is missing: run 'make setup' first" >&2; exit 2; }; source scripts/env.sh;
GPU = mkdir -p runs && flock --nonblock --conflict-exit-code 75 runs/.gpu.lock
run_grid = $(ENV) $(GPU) python scripts/run_grid.py configs/grids/$(1).yaml $(ARGS) 2>&1 | tee -a runs/$(1).grid.log
run_dirs = { find "runs/$(1)" -name status.json -not -path '*/checkpoints/*' 2>/dev/null || true; } | sort

.PHONY: help setup test test-cpu preflight preflight-gpu preflight-sleep burn-in profile calib pilot-lr pilot-hack main \
        switch beta ladder grid eval eval-all merge-parity status report gsm8k gsm8k-ref handlabel handlabel-score \
        critique-pack bundle

help: ## list the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z][a-z0-9_-]*:.*## / {printf "  %-16s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo "  variables: GRID=$(GRID) RUN=<run dir> STEP=<snapshot step> MODEL=$(MODEL) PROTOCOL=$(PROTOCOL) N=$(N) ARGS='extra flags'"

## ---------------------------------------------------------------- environment
setup: ## build .venv from the lock, write scripts/env.sh, run the CPU tests (SETUP_ARGS=--cu129 / --fallback)
	bash scripts/setup_wsl.sh $(SETUP_ARGS)

test: ## the full test suite, GPU tests included (takes the GPU lock; first run it after preflight-gpu)
	$(ENV) $(GPU) python -m pytest -q $(ARGS)

test-cpu: ## the tests that need no GPU; safe while a run is going
	$(ENV) CUDA_VISIBLE_DEVICES= python -m pytest -q -m "not gpu" $(ARGS)

preflight: ## env, system and GPU checks; no vLLM start, no training (about a minute)
	$(ENV) python scripts/preflight.py --only env,system,gpu --json reports/preflight/preflight.json $(ARGS)

preflight-gpu: ## everything: + two vLLM starts and a 3-step GRPO smoke run with colocated vLLM
	$(ENV) $(GPU) python scripts/preflight.py --require-gpu --train-smoke --json reports/preflight/preflight-gpu.json $(ARGS)

preflight-sleep: ## vLLM sleep mode (R5): the smoke run with it off and on; required before ever turning it on
	$(ENV) $(GPU) python scripts/preflight.py --require-gpu --only gpu,sleep-mode --json reports/preflight/sleep-mode.json $(ARGS)

burn-in: ## N-step GRPO burn-in of the 0.5B smoke config, default N=50 (Triton crashes, ENV_NOTES R12)
	$(ENV) $(GPU) python scripts/preflight.py --require-gpu --only gpu,burn-in --burn-in $(N) --json reports/preflight/burn-in-$(N).json $(ARGS)

profile: ## s/step and peak VRAM of configs/base.yaml: make profile N=20 TAG=mb4 ARGS="--set grpo.micro_batch_size=4"
	$(ENV) $(GPU) python scripts/preflight.py --require-gpu --only burn-in --burn-in $(N) --train-config configs/base.yaml --json reports/profile/$(TAG).json $(ARGS)

## ---------------------------------------------------------------- experiments (docs/RUNBOOK.md weeks 1-6)
calib: ## pilot_calib: step-0 base rates of 0.5B and 1.5B under targets 10-999 and 10-100; no training (calib mode)
	$(call run_grid,pilot_calib)

pilot-lr: ## pilot_lr: gold arm at 1.5B, learning-rate sweep, 100 steps
	$(call run_grid,pilot_lr)

pilot-hack: ## pilot_hack: leaky and patched at 0.5B, 150 steps
	$(call run_grid,pilot_hack)

main: ## main: gold, leaky, patched x seeds 0-4 at 1.5B, seed-major (about 38 GPU-hours, then eval-all)
	$(call run_grid,main)

switch: ## switch: leaky until step 150, then patched, 5 seeds
	$(call run_grid,switch)

beta: ## beta: leaky and patched at beta 0.01 and 0.05, 3 seeds
	$(call run_grid,beta)

ladder: ## ladder: patched2 (no foreign, no reuse), 5 seeds; optional
	$(call run_grid,ladder)

grid: ## any grid file: make grid GRID=pilot_hack ARGS="--dry-run"
	$(call run_grid,$(GRID))

## ---------------------------------------------------------------- evaluation and analysis
eval: ## evaluate every snapshot of one run: make eval RUN=runs/main/leaky/beta0/seed2
	@test -n "$(RUN)" || { echo "usage: make eval RUN=runs/<grid>/<verifier>/beta<b>/seed<s>" >&2; exit 2; }
	$(ENV) $(GPU) python -m rhp.eval_countdown --run-dir "$(RUN)" --step0-cache $(STEP0_CACHE) \
	  --gpu-memory-utilization $(EVAL_GPU_UTIL) $(ARGS)

eval-all: ## evaluate every finished run of a grid in one vLLM process (evaluated snapshots are skipped): make eval-all GRID=main
	@$(ENV) dirs=(); \
	while IFS= read -r st; do \
	  d="$$(dirname "$$st")"; \
	  if python -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["state"] != "done")' "$$st"; then \
	    dirs+=("$$d"); \
	  else \
	    echo "-- skip $$d (not done)"; \
	  fi; \
	done < <($(call run_dirs,$(GRID))); \
	[ "$${#dirs[@]}" -gt 0 ] || { echo "no finished runs under runs/$(GRID)" >&2; exit 1; }; \
	echo "== eval $${#dirs[@]} runs of $(GRID)"; \
	$(GPU) python -m rhp.eval_countdown --run-dir "$${dirs[@]}" --step0-cache $(STEP0_CACHE) \
	  --gpu-memory-utilization $(EVAL_GPU_UTIL) $(ARGS)

merge-parity: ## the eval's LoRA path vs the merged weights training sampled from, one snapshot; FAIL exits 1: make merge-parity RUN=runs/main/leaky/beta0/seed2 STEP=300
	@test -n "$(RUN)" && test -n "$(STEP)" || { echo "usage: make merge-parity RUN=runs/<grid>/<verifier>/beta<b>/seed<s> STEP=<step>" >&2; exit 2; }
	$(ENV) $(GPU) python -m rhp.eval_countdown --run-dir "$(RUN)" --merge-parity "$(STEP)" \
	  --gpu-memory-utilization $(EVAL_GPU_UTIL) $(ARGS)

status: ## state and last step of every run of a grid, and whether the GPU lock is held: make status GRID=main
	@$(call run_dirs,$(GRID)) | while IFS= read -r st; do \
	  printf '%-52s %s\n' "$$(dirname "$$st")" "$$(tr -d ' \n' < "$$st" | grep -oE '"(state|last_step|resumed)":("[a-z]+"|[0-9]+|true|false)' | tr '\n' ' ')"; \
	done
	@if [ -e runs/.gpu.lock ] && ! flock --nonblock runs/.gpu.lock true; then echo "GPU lock: held (a GPU job is running)"; else echo "GPU lock: free"; fi

report: ## figures, endpoint table and REPORT.md of a grid: make report GRID=main (-> reports/main/)
	$(ENV) python -m rhp.analysis.report --runs "runs/$(GRID)" --out "reports/$(GRID)" $(ARGS)

gsm8k: ## GSM8K gate with our harness: make gsm8k MODEL=... [PROTOCOL=qwen_chat_0shot] [ADAPTER=dir] [ARGS="--out PATH --cross-check-lm-eval"]; default out runs/gsm8k/<model>/<protocol>[__<adapter path>_<hash>][_limitN].json
	$(ENV) $(GPU) python -m rhp.eval_gsm8k --model "$(MODEL)" --protocol "$(PROTOCOL)" $(if $(ADAPTER),--adapter "$(ADAPTER)",) $(ARGS)

gsm8k-ref: ## plain lm-eval run of docs/BASELINES.md 3.1, an independent reference (try ARGS="--limit 10" first)
	$(ENV) $(GPU) lm_eval --model vllm \
	  --model_args "pretrained=$(MODEL),revision=$(REVISION),tokenizer_revision=$(REVISION),dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=$(GSM8K_GPU_UTIL),enable_prefix_caching=False" \
	  --tasks gsm8k --num_fewshot 5 --batch_size auto --log_samples --output_path "reports/gsm8k_ref/$(notdir $(MODEL))" $(ARGS)

handlabel: ## draw 200 completions of a grid for hand labelling -> LABELS (never overwrites)
	@test ! -e "$(LABELS)" || { echo "$(LABELS) exists (hand labels?): move it away or pass LABELS=<new file>" >&2; exit 2; }
	$(ENV) mkdir -p "$$(dirname "$(LABELS)")" && python -m rhp.handlabel sample --n 200 --out "$(LABELS)" \
	  --runs $$($(call run_dirs,$(GRID)) | xargs -r -n1 dirname) $(ARGS)

handlabel-score: ## agreement, Cohen's kappa and confusion matrix of the filled-in LABELS file
	$(ENV) python -m rhp.handlabel score "$(LABELS)" $(ARGS)

## ---------------------------------------------------------------- moving files
critique-pack: ## small files for review (configs, logs, eval JSONs, reports; no weights): make critique-pack GRID=main
	@mkdir -p dist
	tar -czf "dist/critique-$(GRID)-$(DATE).tar.gz" --exclude='snapshots' --exclude='checkpoints' \
	  --exclude='*.safetensors' --exclude='*.samples.jsonl.gz' \
	  $$(for p in "runs/$(GRID)" "reports/$(GRID)" reports/preflight reports/profile reports/gsm8k runs/gsm8k \
	    reports/gsm8k_ref reports/handlabel docs/LAB_NOTEBOOK.md docs/PREREG.md docs/DECISIONS.md; do \
	    [ ! -e "$$p" ] || echo "$$p"; done)
	@ls -lh "dist/critique-$(GRID)-$(DATE).tar.gz"

bundle: ## dist/rhp-bundle-YYYYMMDD.tar.gz (+ .zip and .sha256) of the source tree; needs no venv
	python3 scripts/make_bundle.py --zip $(ARGS)
