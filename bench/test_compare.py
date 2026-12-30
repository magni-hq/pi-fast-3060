import pytest
from bench.compare_actions import compare

REF = dict(n=1, draws=2, actions_0=[[1, 2]], actions_0_1=[[2, 1]])


@pytest.mark.parametrize("change", [dict(n=2), dict(draws=1), dict(actions_0=[[1, 2, 3]]),
                                    dict(actions_0=[1, 2]), dict(actions_0_1=[[1, float("nan")]]),
                                    dict(seed=1), dict(noise_0=[0])])
def test_reject(change):
    with pytest.raises(ValueError):
        compare(REF, {**REF, **change})


def test_last_draw():
    assert compare(REF, dict(REF, actions_0_1=[[3, 1]]))[1] == [0, 1]
