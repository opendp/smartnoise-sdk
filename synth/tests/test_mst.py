import subprocess
import os
from unittest import mock


import numpy as np
import pandas as pd
import pytest
from mbi import Dataset, Domain, LinearMeasurement

from snsynth.mst import MSTSynthesizer

git_root_dir = subprocess.check_output("git rev-parse --show-toplevel".split(" ")).decode("utf-8").strip()

csv_path = os.path.join(git_root_dir, os.path.join("datasets", "PUMS.csv"))

df = pd.read_csv(csv_path)
df = df.drop(["income"], axis=1)
df = df.sample(frac=1, random_state=42)

class TestMST():

    @classmethod
    def setup_class(cls) -> None:
        print("Setting up class")
        cls.mst = MSTSynthesizer()
        print("Setup class")
        print(cls.mst)

    def test_fit(self):
        self.df_non_continuous = df[['sex','educ','race','married']]
        self.mst.fit(self.df_non_continuous)
        assert self.mst

    def test_sample(self):
        self.df_non_continuous = df[['sex','educ','race','married']]
        self.mst.fit(self.df_non_continuous)
        sample_size = len(df)
        synth_data = self.mst.sample(sample_size)
        assert synth_data.shape == self.df_non_continuous.shape


def _fit_with_measurements(n_rows, measurements):
    """Fit two binary columns of zeros, replacing the noisy measurements."""
    synth = MSTSynthesizer(epsilon=1.0, delta=1e-6)
    data = Dataset(np.zeros((n_rows, 2), dtype=int), Domain(["a", "b"], [2, 2]))
    scores = []

    def select_first(q, eps, sensitivity, **kwargs):
        scores.append(float(q[0]) / sensitivity)
        return 0

    with mock.patch.object(synth, "measure", side_effect=lambda *args: list(measurements)), \
            mock.patch.object(synth, "exponential_mechanism", side_effect=select_first):
        synth.MST(data, synth.epsilon, synth.delta)
    return synth, scores


def _one_way(a, b):
    return [
        LinearMeasurement(np.array(a), ("a",), 1.0),
        LinearMeasurement(np.array(b), ("b",), 1.0),
    ]


def test_selection_score_changes_by_at_most_its_sensitivity():
    measurements = _one_way([105.0, -5.0], [-5.0, 105.0])
    _, before = _fit_with_measurements(100, measurements)
    _, after = _fit_with_measurements(101, measurements)
    assert len(before) == len(after) == 1
    assert abs(after[0] - before[0]) <= 1.0 + 1e-3


@pytest.mark.parametrize("n_rows", [100, 101, 250])
def test_total_and_default_sample_size_come_from_measurements(n_rows):
    synth, _ = _fit_with_measurements(n_rows, _one_way([90.0, 30.0], [70.0, 40.0]))
    assert float(synth.synthesizer.total) == pytest.approx(115.0)
    assert synth.num_rows == 115


def test_total_is_estimated_before_cells_are_merged():
    synth = MSTSynthesizer(epsilon=1.0, delta=1e-6)
    data = pd.DataFrame({
        "a": [0] * 300 + [1] * 200 + [2, 3, 4, 5],
        "b": [0, 1] * 252,
    })
    with mock.patch("snsynth.mst.mst.gaussian_noise", side_effect=lambda sigma, size: [0.0] * size):
        synth.fit(data, categorical_columns=["a", "b"])
    assert synth.synthesizer.domain.size("col0") == 3  # two kept cells and one merged cell
    assert len(synth.sample()) == len(data)
    assert len(synth.sample(20)) == 20
