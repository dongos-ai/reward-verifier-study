"""Analysis of rhp runs (SPEC 8.4 and 9).

Modules (none is imported here, so `import rhp.analysis.stats` does not pull in matplotlib):

  keys          the mapping between rhp metric names and the keys TRL writes into train_log.jsonl
  loaders       run directories -> pandas DataFrames, tolerant of in-progress and failed runs
  stats         seed-level intervals and tests (t, paired t, bootstrap, Fieller, permutation, TOST,
                Holm, Cohen's d)
  onset         hack onset steps and the onset-order test of H2
  endpoints     per-run endpoints, derived metrics and seed-paired contrasts between arms, and the
                GSM8K accuracy of the final adapters (rhp.eval_gsm8k summaries)
  availability  per-instance gap availability and availability-stratified rates
  plots         the report's figures (PNG + CSV)
  report        python -m rhp.analysis.report: summary.json, endpoints.csv, REPORT.md, figures
  power         minimum detectable effects for n seeds per arm (python -m rhp.analysis.power)

All of them import with the standard library plus numpy, scipy, pandas, matplotlib and PyYAML
(SPEC 1); synthetic input in the same formats comes from scripts/make_fake_runs.py.
"""
