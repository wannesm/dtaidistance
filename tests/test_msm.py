import pytest
from dtaidistance import util_numpy


numpyonly = pytest.mark.skipif("util_numpy.test_without_numpy()")


@numpyonly
def test_distance_different_lengths():
    with util_numpy.test_uses_numpy():
        from dtaidistance import msm
        s1 = [1., 2, 3, 4, 5]
        s2 = [1., 2, 3]
        # Two merges: 5 into 4 and 4 into 3, each costs sm_cost + 1
        assert msm.distance(s1, s2, sm_cost=0.1) == pytest.approx(2.2)
        assert msm.distance(s2, s1, sm_cost=0.1) == pytest.approx(2.2)


if __name__ == "__main__":
    test_distance_different_lengths()
