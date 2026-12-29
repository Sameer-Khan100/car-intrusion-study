import numpy as np

from car_intrusion.modules.detectors.autoencoder import Autoencoder
from car_intrusion.modules.detectors.timing import TimingRule
from car_intrusion.modules.windows.schemas import CHANGE_RATE, COUNT, Windows


def normal(size=200, seed=0):
    generator = np.random.default_rng(seed)
    features = np.zeros((size, 3, 19), dtype=np.float32)
    features[:, :, COUNT] = np.array([100, 10, 1]) + generator.integers(-1, 2, (size, 3))
    features[:, :, CHANGE_RATE] = 0.5 + 0.05 * generator.standard_normal((size, 3, 8))
    return Windows("n", np.array([1, 2, 3]), features, np.zeros(size, dtype=bool))


def changed(edit):
    windows = normal(size=20, seed=1)
    edit(windows.features)
    return windows


def test_timing_rule_flags_too_often_too_rarely_and_unknown_ids():
    rule = TimingRule()
    rule.fit([normal()])
    usual = rule.score(normal(seed=2)).max()

    def double(features):
        features[:, 1, COUNT] *= 2

    def silence(features):
        features[:, 0, COUNT] = 0

    assert rule.score(changed(double)).min() > usual
    assert rule.score(changed(silence)).min() > usual
    stranger = Windows("s", np.array([1, 2, 3, 9]), np.zeros((1, 4, 19), np.float32), np.zeros(1))
    stranger.features[0, :, COUNT] = [100, 10, 1, 50]
    assert rule.score(stranger)[0] == 50


def test_silent_periods_do_not_hide_a_doubled_rate():
    quiet = normal()
    quiet.features[:20, :, COUNT] = 0
    rule = TimingRule()
    rule.fit([quiet])
    doubled = changed(lambda features: features.__setitem__((slice(None), 0, COUNT), 200))
    assert rule.score(quiet).max() < 5
    assert rule.score(doubled).min() > 50


def test_timing_rule_is_blind_to_the_data_bytes():
    rule = TimingRule()
    rule.fit([normal()])

    def freeze(features):
        features[:, :, CHANGE_RATE] = 0

    assert (rule.score(changed(freeze)) == rule.score(normal(size=20, seed=1))).all()


def test_autoencoder_flags_frozen_bytes_and_is_repeatable():
    first, second = Autoencoder(epochs=5, device="cpu"), Autoencoder(epochs=5, device="cpu")
    first.fit([normal()])
    second.fit([normal()])
    held_out = normal(seed=2)
    assert (first.score(held_out) == second.score(held_out)).all()

    def freeze(features):
        features[:, 1, CHANGE_RATE] = 0

    assert first.score(changed(freeze)).min() > first.score(held_out).max()
