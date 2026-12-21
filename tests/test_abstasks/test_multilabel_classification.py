from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from datasets import Dataset, DatasetDict
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier

import mteb
from mteb.mocks.mock_tasks import MockMultilabelClassification
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta

if TYPE_CHECKING:
    from pathlib import Path

    from torch.utils.data import DataLoader


class _RenamedLabelMultilabelClassification(MockMultilabelClassification):
    label_column_name = "labels"

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        super().load_data(num_proc=num_proc, **kwargs)
        self.dataset = self.dataset.rename_column("label", "labels")


@pytest.mark.parametrize(
    ("task_cls", "max_eval_samples", "expected_rows"),
    [
        (MockMultilabelClassification, 4, 4),
        (MockMultilabelClassification, 6, 6),
        (MockMultilabelClassification, None, 6),
        (_RenamedLabelMultilabelClassification, 4, 4),
    ],
)
def test_max_eval_samples_caps_the_scored_rows(
    tmp_path: Path,
    task_cls: type[MockMultilabelClassification],
    max_eval_samples: int | None,
    expected_rows: int,
):
    task = task_cls()
    task.max_eval_samples = max_eval_samples
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    mteb.evaluate(model, task, prediction_folder=tmp_path, cache=None)

    with task._predictions_path(tmp_path).open() as f:
        predictions = json.load(f)["default"]["test"]

    assert len(predictions) == task.n_experiments
    assert all(len(experiment) == expected_rows for experiment in predictions)


class _SampledTrainMultilabelClassification(MockMultilabelClassification):
    # one neighbor and two rows per label out of a larger train split, so the score
    # depends on which training rows are drawn
    samples_per_label = 2
    evaluator_model = KNeighborsClassifier(n_neighbors=1)

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        split = Dataset.from_dict(
            {
                "text": [f"This is sentence number {i}" for i in range(12)],
                "label": [[i % 3] for i in range(12)],
            }
        )
        self.dataset = DatasetDict({"train": split, "test": split})
        self.data_loaded = True


def test_evaluating_twice_gives_the_same_scores():
    # the training rows are drawn per subset, so nothing carries over from one
    # evaluation of the same task object to the next
    task = _SampledTrainMultilabelClassification()
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    first, second = (mteb.evaluate(model, task, cache=None)[0] for _ in range(2))
    assert first.scores == second.scores


class _CoordinateEncoder(AbsEncoder):
    mteb_model_meta = ModelMeta.create_empty()

    def encode(self, inputs: DataLoader, **kwargs: Any) -> np.ndarray:
        return np.array([[float(text)] for batch in inputs for text in batch["text"]])


def _label_task(
    train_labels: list[list[str]], test_labels: list[list[str]]
) -> MockMultilabelClassification:
    task = MockMultilabelClassification(seed=42)
    task.n_experiments = 2
    # Five copies of each point give unanimous votes with the default five neighbors.
    task.samples_per_label = 5 * len(train_labels)
    task.dataset = DatasetDict(
        train=Dataset.from_dict(
            {
                "text": [str(i) for i in range(len(train_labels))] * 5,
                "label": train_labels * 5,
            }
        ),
        test=Dataset.from_dict({"text": ["0.1", "0.9"], "label": test_labels}),
    )
    task.data_loaded = True
    return task


@pytest.mark.parametrize("multioutput", [False, True], ids=["knn", "logistic"])
@pytest.mark.filterwarnings("ignore:unknown class.*will be ignored:UserWarning")
def test_legacy_task_keeps_scores_and_prediction_columns(
    tmp_path: Path, multioutput: bool
) -> None:
    task = _label_task([["a", "b"], ["c"]], [["a"], ["c"]])
    if multioutput:
        task.evaluator_model = MultiOutputClassifier(
            LogisticRegression(random_state=42)
        )

    scores = task.evaluate(
        _CoordinateEncoder(), encode_kwargs={}, prediction_folder=tmp_path
    )["default"]

    for metric in ("accuracy", "hamming", "f1", "lrap"):
        assert scores[metric] == 1.0
    with task._predictions_path(tmp_path).open() as f:
        predictions = json.load(f)["default"]["test"]
    assert predictions == [[[1, 0], [0, 1]]] * task.n_experiments


@pytest.mark.parametrize("multioutput", [False, True], ids=["knn", "logistic"])
def test_training_only_false_positive_counts_when_opted_in(
    tmp_path: Path, multioutput: bool
) -> None:
    task = _label_task([["a", "b"], ["c"]], [["a"], ["c"]])
    task.include_train_labels = True
    if multioutput:
        task.evaluator_model = MultiOutputClassifier(
            LogisticRegression(random_state=42)
        )

    scores = task.evaluate(
        _CoordinateEncoder(), encode_kwargs={}, prediction_folder=tmp_path
    )["default"]

    # Only the second row matches exactly. On the first, a and b tie for first place.
    expected = {"accuracy": 1 / 2, "hamming": 3 / 4, "f1": 2 / 3, "lrap": 3 / 4}
    for metric, value in expected.items():
        assert scores[metric] == pytest.approx(value)
    for experiment in scores["scores_per_experiment"]:
        assert experiment == pytest.approx(expected)

    with task._predictions_path(tmp_path).open() as f:
        predictions = json.load(f)["default"]["test"]
    assert predictions == [[[1, 1, 0], [0, 0, 1]]] * task.n_experiments


def test_eval_cap_cannot_hide_a_training_label() -> None:
    task = _label_task([["a", "b"], ["c"]], [["a"], ["c"]])
    task.dataset["test"] = Dataset.from_dict(
        {
            "text": ["0.1", "0.9"] * 5 + ["0.25"],
            "label": [["a"], ["c"]] * 5 + [["a", "b"]],
        }
    )
    # The four sampled rows omit the only occurrence of b in the test split.
    task.include_train_labels = True
    task.max_eval_samples = 4
    result = mteb.evaluate(_CoordinateEncoder(), task, cache=None, co2_tracker=False)[0]
    assert result.scores["test"][0]["accuracy"] == 0.5
    assert result.scores["test"][0]["main_score"] == 0.75


def test_unpredicted_training_label_does_not_lower_macro_f1() -> None:
    task = _label_task([["a"], ["b"], ["c"]], [["a"], ["b"]])
    task.include_train_labels = True
    scores = task.evaluate(_CoordinateEncoder(), encode_kwargs={})["default"]
    assert scores["f1"] == 1.0


@pytest.mark.parametrize(
    ("include_train_labels", "lrap"), [(False, 3 / 4), (True, 5 / 12)]
)
@pytest.mark.filterwarnings("ignore:unknown class.*will be ignored:UserWarning")
def test_training_label_can_change_rank_without_a_positive_prediction(
    include_train_labels: bool, lrap: float
) -> None:
    task = _label_task([["a"], ["b"], ["c"]], [["c"], ["a"]])
    task.include_train_labels = include_train_labels
    task.evaluator_model = MultiOutputClassifier(LogisticRegression(random_state=42))

    # b stays below 0.5 but outranks the target in both rows. Keeping it
    # moves the relevant labels from ranks 2 and 1 to ranks 3 and 2.
    scores = task.evaluate(_CoordinateEncoder(), encode_kwargs={})["default"]
    assert scores["lrap"] == pytest.approx(lrap)
    assert scores["accuracy"] == 0.0
