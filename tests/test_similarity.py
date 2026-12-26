import numpy as np
import pytest

from dtaidistance.similarity import squash


@pytest.mark.parametrize("base", [None, 2.0])
def test_squash_gaussian_preserves_sign_and_parameters(base):
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    result, r, x0 = squash(
        x, r=2.0, base=base, method="gaussian",
        keep_sign=True, return_params=True,
    )
    exponent = -(x / 2.0) ** 2
    expected = np.sign(x) * (
        1.0 - (np.exp(exponent) if base is None else base ** exponent)
    )
    np.testing.assert_allclose(result, expected)
    assert r == 2.0
    assert x0 == 0.0


def test_squash_gaussian_quantile_hits_requested_target():
    x = np.arange(5, dtype=float)
    result = squash(x, method="gaussian", cover_quantile=(0.5, 0.75))
    assert result[2] == pytest.approx(0.75)
    assert np.all(np.diff(result) > 0.0)


def test_squash_unsupported_method_still_raises():
    with pytest.raises(ValueError, match="Unknown value for method"):
        squash(np.array([0.0, 1.0]), method="unsupported")
