# Changelog

All notable changes to NeuPI. Versions follow [semantic versioning](https://semver.org/);
each release is on [PyPI](https://pypi.org/project/neupi/) and
[GitHub](https://github.com/Shivvrat/NeuPI/releases).

## 1.5.1 (2026-12-16)

### Changed
- `make_query_masks` and `QueryDataset.from_split` without `seed` draw the split from torch's
  global random number generator, so unseeded calls differ and follow `torch.manual_seed`.
  Before, every unseeded call returned the same split. Seeded calls are unchanged.
- `OAUAI` requires `threshold` strictly between 0 and 1 and raises `ValueError` otherwise.

### Fixed
- `SinglePassInferenceEngine.run` puts the model in eval mode on every call, so a model trained
  after the engine was built no longer runs with batch statistics or dropout.
- `mark_unobserved` and `evaluate_log_likelihood` accept boolean and integer assignments: unobserved
  variables were scored as 1 instead of summed out (boolean) or raised an error (integer).
- Time limits reject NaN, which was accepted and never expired.
- `time_limit_reached` is True only when the time limit could cut the work short: ITSELF refinement,
  or a discretizer that takes a deadline. Thresholding with an expired budget no longer reports it.
- `ThresholdDiscretizer` keeps evidence values when given `evidence_mask`; a threshold of 0
  turned evidence 0 into 1.
- `GUIDETrainer` leaves out of the student's loss the queries whose database answer has zero
  probability so far, instead of training them toward all-zero labels.
- `GUIDETrainer.fit` keeps the loader's sampler or batch sampler (custom samplers were replaced by
  sequential order, and batch samplers failed) and raises a clear error for unbatched loaders.
- Docs: the README and the methods page list only the methods the library implements, and the
  discretization notebook names `OAUAI` and passes the masks to the discretizers in the right order.

## 1.5.0 (2026-11-13)

### New
- `GUIDETrainer` (NeurIPS 2024, Algorithm 1): teacher-student training, in which a teacher fitted
  to each mini-batch with ITSELF supplies labels for the student. Same `fit` interface as
  `SelfSupervisedTrainer`.
- `default_hparams(method, model_type)`: default hyperparameters for SSMP and GUIDE
  (network, optimizer, scheduler, trainer, epochs and model selection, ITSELF and the
  discretizers) as keyword-argument dicts.

### Changed
- `SelfSupervisedTrainer.fit` and `GUIDETrainer.fit` take `selection`, which sets how the
  epoch to keep is chosen on the validation set: `"assignment"` (default, the mean negative
  log-likelihood of the thresholded answers), `"loss"` (the relaxed validation loss) or a function `selection(model, val_dataloader) -> float`. The chosen
  epoch's score is in `best_val_score`; `evaluate_assignments` computes the default score.
- `entropy_weight` (in `SelfSupervisedTrainer`, `ITSELF_Engine` and `GUIDETrainer`) may be
  negative, giving an entropy bonus that keeps the outputs soft during training.

### Fixed
- `KNearestDiscretizer` and `OAUAI` chose arbitrarily on trained networks whose logits are so
  large that the sigmoid rounds to exactly 0 or 1. The inference engines now pass the logits,
  and both discretizers rank variables by them (`k_nearest_from_logits` in float64).
- `OAUAI` measures uncertainty as the distance from the discretizer's threshold, so a
  threshold other than 0.5 ranks the variables correctly.

## 1.4.0 (2026-11-11)

### New
- Wheels for macOS (Apple silicon) and Windows (x86_64) besides Linux x86_64, and a source
  distribution on PyPI, so other platforms can build from source. Every wheel is installed
  and tested in CI before release.
- `make_query_masks` and `QueryDataset` build queries in the four-tensor format: query and
  unobserved variables given by index or as a random share of the variables, shared by all
  queries or drawn per query. `QueryDataset` hides the values of non-evidence variables.
- `save_solver` / `load_solver` save a trained network with its embedding and the
  arguments that rebuild them, plus optional metadata; loading uses
  `torch.load(weights_only=True)`.
- `score_assignments`, `exact_inference` (exact MPE or Marginal MAP by enumeration, for
  queries with few query variables) and `compare_assignments` (mean log-likelihood and the
  gap to a reference per method, with an optional evidence check).
- `SelfSupervisedTrainer.fit` takes `verbose` (default True, the current output) and a
  per-epoch `callback` that can stop training; the per-epoch losses, learning rate and
  duration are kept in `trainer.history`.

### Changed
- Requires Python 3.9 or newer (3.8 is end of life).
- `cython` and `setuptools` are no longer runtime dependencies (they are only needed to
  build).
- Building without OpenMP is supported (`NEUPI_OPENMP=0`; the default on macOS), with the
  UAI parser's parallel loops then running serially.

### Fixed
- The UAI parser used the C type `long` for int64 arrays, which is 32-bit on Windows.

### Development
- CI runs ruff and mypy; `pip install -e ".[dev]"` installs the pinned versions.
- Added `CONTRIBUTING.md`, this changelog and issue templates.

## 1.3.1 (2026-11-05)

### New
- Time limits for inference. `SinglePassInferenceEngine` and `ITSELF_Engine` take a
  `time_limit` in seconds per batch of queries (batch size 1 for a per-query limit),
  covering the forward pass, the ITSELF refinement and the discretizer, plus per-stage limits
  (`refinement_time_limit`, `discretizer_time_limit`) in seconds or as a percentage of
  `time_limit` (e.g. `"30%"`). When a budget runs out the best incumbent is returned, at
  worst the thresholded assignment. `run` also reports `elapsed_seconds`,
  `time_limit_reached` and (ITSELF) `refinement_steps_run` per batch.
- ITSELF keeps time back for a search discretizer so refinement cannot use the whole budget:
  the `discretizer_time_limit` if given, otherwise `discretizer_time_fraction` of the budget
  (default 10%).
- `KNearestDiscretizer`, `OAUAI` and `BestOfDiscretizer` take their own `time_limit` and an
  optional `deadline` from the engines; discretizers without a `deadline` argument still work.

### Fixed
- `KNearestDiscretizer` accepts float64/float16 probabilities.
- `MLP` without an embedding raises a clear `ValueError`.
- `ITSELF_Engine` creates its optimizer once at construction, so PyTorch's lazy imports are
  not charged to the first batch's time budget.
- Docs: front page, API reference and the `docs` extra.

## 1.3.0 (2026-11-04)

### Breaking / behaviour changes
- `SumProductNetwork` scores are exact: Bernoulli leaves compute `log(x*p + (1-x)*(1-p))`
  and sum weights use `log(w)` without smoothing. Scores differ from 1.2.0.
- `SumProductNetwork` raises on graphs with no single root, unreachable nodes or cycles.

### New
- `ProbabilisticGraphicalModel` reads Markov and Bayesian networks in UAI format, detected
  from the header (`network_type`). `MarkovNetwork` remains as an alias.
- `MADE` works as an evaluator: `forward` returns the log-likelihood, `get_logits` the
  network outputs.

### Fixed
- Pairwise models without unary factors (or without pairwise factors) no longer crash.
- Non-binary UAI models raise a clear error.
- SPN children are read from the JSON links, so any node order and DAGs work.
- Evaluators accept bool/int and unbatched input, check the input width and return scores on
  the input's device; SPN evaluates half precision in float32; MADE accepts any dtype.
- `apply_evidence` and `DiscreteEmbedder` treat integer/float masks as boolean masks.
- The trainer handles batches of one sample with BatchNorm.
- `factory()` no longer reports constructor errors as unregistered names.

## 1.2.0 (2026-11-01)

- Marginal MAP: unobserved variables are marginalized in the trainer, ITSELF and the
  discretizers (probabilistic circuits only).
- `BestOfDiscretizer` (e.g. OAUAI | k-Nearest from SINE).
- `KNearestDiscretizer` / `OAUAI`: `k` may be a fraction of the query variables, with
  `max_k`; OAUAI takes an optional exact oracle.
- ITSELF: early stopping (`tol`, `patience`), `freeze_batchnorm` and the entropy penalty.
- Trainer: entropy penalty, validation-based model selection and an LR scheduler.
- `MLP`: BatchNorm is off by default, as in the papers. Models saved with 1.1.0 defaults
  need `use_batchnorm=True` to load.
- Wheels are built without `-march=native` and `-ffast-math`, so they run on any x86_64 CPU.

## 1.1.0 and 1.0.3 (2025-11-17)

- Fixed the number of variables computed by `SumProductNetwork`.

## 1.0.0 – 1.0.2 (2025-07)

- First releases.
