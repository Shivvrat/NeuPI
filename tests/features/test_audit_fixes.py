"""Regression tests for query masks, marginalization input types, engine modes, time limits,
GUIDE database labels and loaders, and thresholds."""

from pathlib import Path

import pytest
import torch
from neupi import (
    MLP,
    OAUAI,
    DiscreteEmbedder,
    GUIDETrainer,
    ITSELF_Engine,
    KNearestDiscretizer,
    ProbabilisticGraphicalModel,
    QueryDataset,
    SinglePassInferenceEngine,
    SumProductNetwork,
    ThresholdDiscretizer,
    make_query_masks,
    mpe_log_likelihood_loss,
)
from neupi.utils.pgm_utils import evaluate_log_likelihood, mark_unobserved
from torch.utils.data import DataLoader, Sampler

NETWORKS = Path(__file__).parent.parent.parent / "examples/networks"
GRID = str(NETWORKS / "mn/Grids_17.uai")
NLTCS = str(NETWORKS / "spn/nltcs/spn.json")


@pytest.fixture(scope="module")
def pgm():
    return ProbabilisticGraphicalModel(GRID)


def query_batch(num_examples, num_vars, seed=0):
    gen = torch.Generator().manual_seed(seed)
    samples = torch.randint(0, 2, (num_examples, num_vars), generator=gen).float()
    evidence, query, unobs = make_query_masks(num_examples, num_vars, query_ratio=0.5, seed=seed)
    return samples * evidence, evidence, query, unobs


# --- make_query_masks without a seed ---


def test_unseeded_masks_follow_the_global_rng():
    torch.manual_seed(1)
    first = make_query_masks(1, 40, query_ratio=0.5)[1]
    second = make_query_masks(1, 40, query_ratio=0.5)[1]
    assert not torch.equal(first, second)
    torch.manual_seed(1)
    assert torch.equal(make_query_masks(1, 40, query_ratio=0.5)[1], first)


def test_seeded_masks_are_unchanged():
    _, query, unobs = make_query_masks(1, 12, query_ratio=0.5, unobs_ratio=0.25, seed=0)
    assert query[0].nonzero().flatten().tolist() == [0, 4, 5, 7, 8, 9]
    assert unobs[0].nonzero().flatten().tolist() == [2, 3, 10]
    _, query, _ = make_query_masks(2, 8, query_ratio=0.5, per_example=True, seed=5)
    assert [r.nonzero().flatten().tolist() for r in query] == [[0, 2, 3, 6], [0, 1, 6, 7]]


# --- mark_unobserved with bool and integer assignments ---


@pytest.mark.parametrize("dtype", [torch.bool, torch.long, torch.int32])
def test_mark_unobserved_non_float_input(dtype):
    assignments = torch.tensor([[1, 0, 1]]).to(dtype)
    marked = mark_unobserved(assignments, torch.tensor([[False, True, False]]))
    assert marked.is_floating_point()
    assert torch.isnan(marked[0, 1]) and marked[0, 0] == 1 and marked[0, 2] == 1


def test_mmap_score_does_not_depend_on_assignment_dtype():
    spn = SumProductNetwork(NLTCS)
    gen = torch.Generator().manual_seed(0)
    assignments = torch.randint(0, 2, (5, spn.num_var), generator=gen)
    unobs = torch.zeros(5, spn.num_var, dtype=torch.bool)
    unobs[:, :4] = True
    reference = evaluate_log_likelihood(spn, assignments.float(), unobs)
    for dtype in (torch.bool, torch.long):
        assert torch.allclose(evaluate_log_likelihood(spn, assignments.to(dtype), unobs), reference)


# --- SinglePassInferenceEngine puts the model in eval mode at every run ---


def test_single_pass_runs_in_eval_mode(pgm):
    n = pgm.num_variables
    torch.manual_seed(0)
    model = MLP([16], n, DiscreteEmbedder(n), use_batchnorm=True)
    engine = SinglePassInferenceEngine(model, ThresholdDiscretizer())
    model.train()  # e.g. trained again after the engine was built
    batch = query_batch(1, n)  # a batch of one fails in train mode with BatchNorm
    first = engine.run(batch)["raw_outputs"]
    assert not model.training
    assert torch.equal(engine.run(batch)["raw_outputs"], first)


# --- time limits ---


def test_nan_time_limit_is_rejected(pgm):
    n = pgm.num_variables
    model = MLP([8], n, DiscreteEmbedder(n))
    nan = float("nan")
    with pytest.raises(ValueError):
        SinglePassInferenceEngine(model, ThresholdDiscretizer(), time_limit=nan)
    with pytest.raises(ValueError):
        SinglePassInferenceEngine(model, ThresholdDiscretizer(), time_limit=1.0, discretizer_time_limit=nan)
    with pytest.raises(ValueError):
        OAUAI(pgm, k=2, time_limit=nan)


def test_time_limit_reached_only_when_a_search_could_be_cut(pgm):
    n = pgm.num_variables
    model = MLP([8], n, DiscreteEmbedder(n))
    batch = query_batch(2, n)
    # Thresholding takes no deadline, so nothing can be cut short
    engine = SinglePassInferenceEngine(model, ThresholdDiscretizer(), time_limit=0.0)
    assert not engine.run(batch)["time_limit_reached"].any()
    # A search discretizer given an expired deadline returns its incumbent
    engine = SinglePassInferenceEngine(model, KNearestDiscretizer(pgm, k=4), time_limit=0.0)
    assert engine.run(batch)["time_limit_reached"].all()
    # ITSELF with no budget runs no refinement steps: cut short
    itself = ITSELF_Engine(
        model, pgm, mpe_log_likelihood_loss, torch.optim.Adam, ThresholdDiscretizer(), 1e-3, 5, time_limit=0.0
    )
    assert itself.run(batch)["time_limit_reached"].all()
    # Without a time limit nothing is cut
    itself = ITSELF_Engine(
        model, pgm, mpe_log_likelihood_loss, torch.optim.Adam, ThresholdDiscretizer(), 1e-3, 1
    )
    assert not itself.run(batch)["time_limit_reached"].any()


# --- thresholds ---


def test_threshold_zero_keeps_evidence(pgm):
    probs = torch.tensor([[0.0, 0.3, 1.0]])
    evidence = torch.tensor([[True, False, True]])
    result = ThresholdDiscretizer(0.0)(probs, ~evidence, evidence)
    assert result.tolist() == [[0.0, 1.0, 1.0]]
    # In an engine the evidence values survive any threshold
    n = pgm.num_variables
    batch = query_batch(3, n)
    model = MLP([8], n, DiscreteEmbedder(n))
    final = SinglePassInferenceEngine(model, ThresholdDiscretizer(0.0)).run(batch)["final_assignments"]
    evidence_data, evidence_mask = batch[0], batch[1]
    assert torch.equal(final[evidence_mask].float(), evidence_data[evidence_mask])


@pytest.mark.parametrize("threshold", [0.0, 1.0, -0.1, 1.5])
def test_oauai_rejects_degenerate_thresholds(pgm, threshold):
    with pytest.raises(ValueError):
        OAUAI(pgm, k=2, threshold=threshold)


# --- GUIDE ---


class _ZeroProbabilityAnswers(torch.nn.Module):
    """Scores the teacher's answers (computed without gradients) as impossible."""

    def __init__(self, pgm):
        super().__init__()
        self.pgm = pgm

    def forward(self, x):
        ll = self.pgm(x)
        return ll if torch.is_grad_enabled() else torch.full_like(ll, float("-inf"))


def _guide_dataset(n, num_examples=8):
    gen = torch.Generator().manual_seed(0)
    samples = torch.randint(0, 2, (num_examples, n), generator=gen).float()
    return QueryDataset.from_split(samples, query_ratio=0.5, seed=0)


def test_guide_ignores_queries_without_a_database_answer(pgm):
    n = pgm.num_variables
    torch.manual_seed(0)
    model = MLP([8], n, DiscreteEmbedder(n), use_batchnorm=False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trainer = GUIDETrainer(
        model,
        _ZeroProbabilityAnswers(pgm),
        mpe_log_likelihood_loss,
        torch.optim.Adam(model.parameters(), lr=1e-2),
        teacher_steps=1,
    )
    trainer.fit(DataLoader(_guide_dataset(n), batch_size=4), 1, verbose=False)
    assert torch.isinf(trainer.db_loss).all()
    # No answer in the database: the student has no labels to learn from
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key]), key


class _Reversed(Sampler):
    def __init__(self, data):
        self.n = len(data)

    def __iter__(self):
        return iter(range(self.n - 1, -1, -1))

    def __len__(self):
        return self.n


class _RecordingGUIDE(GUIDETrainer):
    def step(self, batch):
        self.seen.append(batch[0].tolist())
        return super().step(batch)


def _recording_trainer(pgm):
    n = pgm.num_variables
    model = MLP([8], n, DiscreteEmbedder(n), use_batchnorm=False)
    trainer = _RecordingGUIDE(
        model, pgm, mpe_log_likelihood_loss, torch.optim.Adam(model.parameters()), teacher_steps=1
    )
    trainer.seen = []
    return trainer


def test_guide_keeps_the_loader_sampler(pgm):
    dataset = _guide_dataset(pgm.num_variables)
    trainer = _recording_trainer(pgm)
    trainer.fit(DataLoader(dataset, batch_size=3, sampler=_Reversed(dataset)), 1, verbose=False)
    assert trainer.seen == [[7, 6, 5], [4, 3, 2], [1, 0]]


def test_guide_keeps_the_loader_batch_sampler(pgm):
    dataset = _guide_dataset(pgm.num_variables)
    batches = [[5, 1], [0, 2, 7], [3, 4, 6]]
    trainer = _recording_trainer(pgm)
    trainer.fit(DataLoader(dataset, batch_sampler=batches), 1, verbose=False)
    assert trainer.seen == batches


def test_guide_rejects_unbatched_loaders(pgm):
    dataset = _guide_dataset(pgm.num_variables)
    trainer = _recording_trainer(pgm)
    with pytest.raises(ValueError):
        trainer.fit(DataLoader(dataset, batch_size=None), 1, verbose=False)
