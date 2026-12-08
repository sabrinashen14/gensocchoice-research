# GitHub upload guide

This copy includes the original PROSE implementation and attribution, the
approval-based multiwinner simulator, test suites, datasets, and saved results.
Local runtime caches, SQLite model cache, compiled Python files, and prior Git
metadata were excluded. The original source archive is unchanged.

## Upload from your computer

Create an empty GitHub repository, initially private. Extract this archive and
open a terminal in the extracted project folder. Replace the URL below with your
actual repository URL:

```bash
git init
git add .
git commit -m "Add voting simulator, PROSE experiments, tests and saved results"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Retain LICENSE and the original authors' attribution in README.md. See
multiwinner_sim/README.md for the added simulator and RUN_GUIDE.md for PROSE.

## Verification during preparation (2026-11-27)

- Multiwinner simulator: all 7 tests passed.
- Demographic analysis: all 10 tests passed.
- The tests/ and codex/polarized_ds/ suites could not load in the preparation
  environment because openai and/or tenacity were unavailable. These are
  environment/import errors; those suites were not verified in this session.
- No fresh GPT-OSS-20B inference was performed.

Use the dependency setup and offline commands in RUN_GUIDE.md to run the remaining
suites on your configured machine. The simulator uses only the standard library:

```bash
python -m unittest multiwinner_sim.test_core -v
```

Historical results and verification records remain included as saved evidence;
they are distinct from this preparation session's checks.
