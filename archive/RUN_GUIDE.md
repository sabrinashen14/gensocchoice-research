# Run and verify

Run commands from the extracted project root. This package includes supplied
source, the Polarized Issues data, recorded experiments, and new review outputs.
The original archive contents are preserved; new diagnostics and documentation are added.

## Client environment

The supplied environment file pins the historical Python dependencies:

```bash
conda env create -f environment.yml
conda activate gss
python -m pip install tqdm
```

The model server needs a separately installed, hardware-compatible vLLM runtime
and GPT-OSS-20B weights. The commands below assume those are already available;
the client environment does not install or download them.

## Offline checks

```bash
python -m unittest discover -s codex/polarized_ds -p 'test_*.py' -v
python -m unittest discover -s tests -p 'test_*.py' -v
python -m unittest discover -s codex/polarized_ds/analysis -p 'test_*.py' -v
python codex/polarized_ds/validate_results.py --report review_outputs/verification.json
python codex/polarized_ds/review_saved_results.py
python codex/polarized_ds/run_experiment.py --prepare-only --output-root codex/polarized_ds/fresh_prepared
```

Validation preserves the original checksums when relocating recorded data paths.
The optional `--data-root` must point to the directory named `polarized-issues-data`
containing the three topic folders.

## Fresh inference on a suitable GPU host

In the environment with vLLM installed, replace the model path with the actual
local snapshot directory containing `config.json` and the model weights:

```bash
python codex/polarized_ds/serve_vllm.py --model-path /absolute/path/to/gpt-oss-20b
```

Keep the server running. In a separate terminal, activate the client environment:

```bash
conda activate gss
python codex/polarized_ds/run_experiment.py --issue campus_protests --budgets 50 --output-root codex/polarized_ds/fresh_smoke
python codex/polarized_ds/validate_results.py --output-root codex/polarized_ds/fresh_smoke --report codex/polarized_ds/fresh_smoke/verification.json
```

Then run all three topics at all five default budgets:

```bash
python codex/polarized_ds/run_experiment.py --output-root codex/polarized_ds/fresh_results
python codex/polarized_ds/validate_results.py --output-root codex/polarized_ds/fresh_results --report codex/polarized_ds/fresh_results/verification.json
python codex/polarized_ds/review_saved_results.py --results-root codex/polarized_ds/fresh_results --output codex/polarized_ds/fresh_results/diagnostics.csv
```

The client defaults to the local endpoint `http://127.0.0.1:8000/v1` and served
model name `openai/gpt-oss-20b`. Use separate output directories for comparisons:

```bash
python codex/polarized_ds/run_experiment.py --specificity-coeff 1 --output-root codex/polarized_ds/fresh_specificity
python codex/polarized_ds/run_experiment.py --method baseline --output-root codex/polarized_ds/fresh_baseline
```

The baseline option is the repository's proportional-summary baseline, not a
replacement implementation of iterative PROSE. Re-running with the same output
directory resumes/reuses compatible cells; use a new directory for a new run.
An absent endpoint or model weights means inference has not been performed.
