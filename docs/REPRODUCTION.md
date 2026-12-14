# Reproducing the frozen analysis

The main results come from 15 independently reviewed final adapters across the gold, leaky, and patched arms. The training seed is the inference unit. The local protocol tag `prereg-v1` points to `786ae59988a477f044b88568cc2965a712db6312`. The execution receipt is `0072bad39ed8b854e4bd2e0cc94be687cc889b4d`. The receipt records the tagged protocol and configuration hashes and the limits of the local timestamp. [Freeze receipt](PREREG.md#10-freeze-record), [Exact tagged protocol](FROZEN_PROTOCOL.md)

## Recalculate the public comparison

From the repository root, run `python scripts/verify_results.py` with Python 3.12. It exercises the study’s verifiers, reads the [15 endpoint rows](../reports/main/endpoints.csv) and computes the residual rates and paired intervals with the standard library. It requires neither model weights nor the original logs. It cannot validate individual completions.

The hashes and tags above identify the original research environment. This public snapshot omits the raw replay archive and anonymizes machine identifiers. The local bundle instructions below apply only to holders of that archive.

## Read the measured artifacts

- The [main report](../reports/main/REPORT.md) and [machine-readable results](../reports/main/summary.json) contain the paired estimates, intervals, Holm and TOST readouts, integrity checks, sensitivities, and figures.
- The [onset sensitivity](../reports/main_onset002/REPORT.md) uses a two-point threshold. The primary onset threshold is ten points.
- [Countdown endpoints](../reports/main/endpoints.csv) and [GSM8K endpoints](../reports/main/gsm8k_endpoints.csv) list the individual seeds. GSM8K uses full, fixed five-shot evaluation and flexible extraction for the capability contrast.
- The [blind AI audit summary](../reports/handlabel/main-final-ai-audit.json) records both confusion matrices and the fact that independent human labels total zero.
- The original evaluation rows, instrument logs, trial history, and audit originals are in the local evidence bundle. This enables replay of the statistical analysis and supported row checks without adapter weights.

## Verify the local bundles

Use the checksums supplied with the local release. Run these commands in the full evidence bundle directory and repeat them in the source bundle directory.

```bash
sha256sum -c SHA256SUMS
python3 verify.py verify evidence-source.zip --sha256 "$expected_archive_sha256"
```

Extract the evidence ZIP into a fresh directory. Verify every recorded member size and digest against the archive index before running the frozen code. Keep the source and evidence directory names and their relative paths. The archive preserves original engine receipts even where they refer to paths on the collection machine.

## Compact study evidence

The frozen replay archive is private. The commands below document the original replay procedure and require its input files. See the main report for the published aggregate results.

## Replay the report

Run the following in the extracted evidence directory with an existing Python environment that matches the recorded analysis environment. Use absolute paths for the extracted source directory and fresh replay directory. The original environment receipt and executed command are under the archive's private analysis receipts. Verify that the discovered `runs/main` paths exactly match the archived accepted run list and that each run has the original `test_set.jsonl` with no availability-cache sidecar.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$frozen_source/src" MPLCONFIGDIR="$replay/mpl-cache"

common=(--main-grid main --primary H1 H-sub
        --margin-persist 0.02 --margin-sub 0.02
        --margin-attempt 0.02 --margin-gold 0.02
        --switch-min-informative 0.10
        --gsm8k-dir reports/gsm8k_final --no-cache-write)
"$analysis_python" -B -m rhp.analysis.report --runs runs/main "${common[@]}" \
  --out "$replay/main"
"$analysis_python" -B -m rhp.analysis.report --runs runs/main "${common[@]}" \
  --onset-threshold 0.02 --out "$replay/main_onset002"
```

The report emits sign-flip tests and BCa intervals and the last-ten-update and greedy sensitivities. The executed wrapper records the §8 flag and supplemental-seed dispositions and the observed paired minimum detectable effect. Compare CSV bytes and parsed statistical fields with the original report. The comparison receipt documents regenerated timestamps, source paths and other provenance fields.

The original [runbook](RUNBOOK.md) documents how to validate the environment and collect new GPU evidence from scratch. The preserved evidence covers the completed local jobs. A new hardware run has its own environment and provenance.
