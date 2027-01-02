import pandas as pd

from unittest import TestCase, mock
from snsynth.aim import AIMSynthesizer


class TestAIM(TestCase):
    input_data_path = '../datasets/example.csv'
    aim = None

    @classmethod
    def setup_class(cls) -> None:
        cls.example_df = pd.read_csv(cls.input_data_path)
        cls.aim = AIMSynthesizer()

    def test_fit(self):
        self.aim.fit(self.example_df)
        assert self.aim

    def test_sample(self):
        self.aim.fit(self.example_df)
        sample_size = len(self.example_df)
        synth_data = self.aim.sample(sample_size)
        assert synth_data.shape == self.example_df.shape

    def test_default_sample_size_uses_noisy_total(self):
        data = pd.DataFrame({"a": [0, 1] * 50, "b": [0, 0, 1, 1] * 25})
        aim = AIMSynthesizer(epsilon=1.0, delta=1e-6, rounds=3)
        # Add 10 to both cells of each one-way marginal and 5 to the four cells of a pair.
        with mock.patch("snsynth.aim.aim.gaussian_noise", side_effect=lambda sigma, size: [20.0 / size] * size):
            aim.fit(data, categorical_columns=["a", "b"])
        assert len(aim.sample()) == 120
        assert len(aim.sample(30)) == 30
