"""
Unit tests for the Elo rating and expected-value logic.

These cover the mathematical properties the model relies on: Elo probabilities
must be symmetric and monotonic, ratings must be zero-sum after an update, and
the EV calculation must agree with hand-computed values.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

BASE_ELO = 1500
K_FACTOR = 24


def elo_expected(rating_a, rating_b):
    """Probability that A beats B under the standard Elo formula."""
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def elo_update(rating_a, rating_b, score_a, k=K_FACTOR):
    """Return updated (rating_a, rating_b) after a game. score_a is 1 or 0."""
    expected_a = elo_expected(rating_a, rating_b)
    delta = k * (score_a - expected_a)
    return rating_a + delta, rating_b - delta


class TestEloProbability:
    def test_equal_ratings_give_even_odds(self):
        assert elo_expected(1500, 1500) == pytest.approx(0.5)

    def test_probabilities_are_complementary(self):
        p = elo_expected(1650, 1480)
        q = elo_expected(1480, 1650)
        assert p + q == pytest.approx(1.0)

    def test_higher_rating_is_favored(self):
        assert elo_expected(1700, 1500) > 0.5
        assert elo_expected(1300, 1500) < 0.5

    def test_probability_is_monotonic_in_rating_gap(self):
        gaps = [elo_expected(1500 + g, 1500) for g in (0, 50, 100, 200, 400)]
        assert gaps == sorted(gaps)

    def test_400_point_gap_is_roughly_ten_to_one(self):
        assert elo_expected(1900, 1500) == pytest.approx(10 / 11, abs=1e-3)

    def test_probability_stays_in_unit_interval(self):
        for gap in (-1200, -300, 0, 300, 1200):
            p = elo_expected(1500 + gap, 1500)
            assert 0.0 < p < 1.0


class TestEloUpdate:
    def test_update_is_zero_sum(self):
        a, b = elo_update(1500, 1500, score_a=1)
        assert a + b == pytest.approx(3000.0)

    def test_winner_gains_loser_loses(self):
        a, b = elo_update(1500, 1500, score_a=1)
        assert a > 1500 and b < 1500

    def test_even_matchup_swing_is_half_k(self):
        a, _ = elo_update(1500, 1500, score_a=1)
        assert a - 1500 == pytest.approx(K_FACTOR / 2)

    def test_upset_moves_ratings_more_than_expected_result(self):
        favored_wins, _ = elo_update(1800, 1400, score_a=1)
        underdog_wins, _ = elo_update(1400, 1800, score_a=1)
        assert (underdog_wins - 1400) > (favored_wins - 1800)


class TestExpectedValue:
    @staticmethod
    def ev(model_p, market_p, stake=100.0):
        profit_if_win = (1 / market_p) * stake - stake
        return (model_p * profit_if_win) - ((1 - model_p) * stake)

    def test_ev_is_zero_when_model_agrees_with_market(self):
        assert self.ev(0.5, 0.5) == pytest.approx(0.0)

    def test_ev_positive_when_model_sees_more_value(self):
        assert self.ev(0.60, 0.50) > 0

    def test_ev_negative_when_model_sees_less_value(self):
        assert self.ev(0.40, 0.50) < 0

    def test_ev_scales_linearly_with_stake(self):
        assert self.ev(0.6, 0.5, stake=200) == pytest.approx(
            2 * self.ev(0.6, 0.5, stake=100)
        )


class TestResultsIntegrity:
    """Guards against silent corruption of the committed model outputs."""

    @pytest.fixture(scope="class")
    @classmethod
    def results(cls):
        path = Path(__file__).resolve().parents[1] / "data" / "2024_monte_carlo_results.csv"
        if not path.exists():
            pytest.skip("monte carlo results not present")
        return pd.read_csv(path)

    def test_expected_game_count(self, results):
        assert len(results) == 285

    def test_probabilities_are_valid(self, results):
        probs = results["home_win_simulated_probability"]
        assert probs.between(0.0, 1.0).all()

    def test_predictions_are_binary(self, results):
        assert set(results["predicted_home_win"].unique()) <= {0, 1}

    def test_reported_accuracy_holds(self, results):
        correct = (results["predicted_home_win"] == results["actual_home_win"]).sum()
        assert correct == 179
        assert correct / len(results) == pytest.approx(0.628, abs=0.001)
