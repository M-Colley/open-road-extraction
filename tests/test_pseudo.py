import numpy as np
import pytest

from orx.data.pseudo import IGNORE, new_target

GSD = 0.6
PARAMS = dict(
    tau_high=0.9,
    tau_low=0.25,
    gsd=GSD,
    half_width_m=1.5,
    ignore_factor=0,
    min_dist_m=3.0,
    min_len_m=30.0,
)


@pytest.fixture
def chip():
    base = np.zeros((200, 200), np.uint8)
    base[50:53, :] = 1
    prob = np.zeros((200, 200), np.float32)
    # The vertical road is cut by the 3 m exclusion zone around the OSM road. Only the part
    # below row 58 is 30 m or longer.
    prob[:, 150:154] = 0.95
    prob[100:110, 20:30] = 0.95  # short blob, skeleton below 30 m
    prob[55:58, 40:120] = 0.95  # strip within 3 m of the OSM road
    prob[150:160, 60:100] = 0.3  # low-confidence patch
    return prob, base, np.ones((200, 200), bool)


def test_new_target_adds_road_and_ignores(chip):
    prob, base, valid = chip
    out = new_target(prob, base, valid, **PARAMS)
    assert (out[70:200, 151:153] == 1).all()
    width = (out[120, 140:165] == 1).sum()
    assert abs(width - 2 * 1.5 / GSD) <= 1
    assert (out[100:110, 20:30] == IGNORE).all()
    assert (out[55:58, 40:120] == IGNORE).all()
    assert (out[150:160, 60:100] == IGNORE).all()
    assert (out[50:53, :] == 1).all()
    assert (out[0:40, 0:140] == 0).all()
    assert (out[:, :140][out[:, :140] == 1] == 1).all()
    assert (out[60:200, :140] == 1).sum() == 0


def test_new_target_invalid_pixels_keep_base(chip):
    prob, base, valid = chip
    base = base.copy()
    base[180:190, 0:20] = IGNORE
    valid[:, 150:154] = False
    valid[0:40, 0:40] = False
    valid[180:190, 0:20] = False
    valid[150:160, 60:100] = False
    out = new_target(prob, base, valid, **PARAMS)
    assert (out[60:200, 150:154] == IGNORE).all()  # prob 0.95 > tau_low, no road added
    assert (out[0:40, 0:40] == base[0:40, 0:40]).all()
    assert (out[180:190, 0:20] == IGNORE).all()
    assert (out[150:160, 60:100] == IGNORE).all()
    assert (out[50:53, :] == 1).all()


def test_new_target_ignore_band_never_overwrites_road(chip):
    prob, base, valid = chip
    plain = new_target(prob, base, valid, **PARAMS)
    out = new_target(prob, base, valid, **(PARAMS | {"ignore_factor": 2}))
    assert ((out == 1) == (plain == 1)).all()
    assert (out[base == 1] == 1).all()
    assert (out[120, [148, 155]] == IGNORE).all()
    assert out[120, 140] == 0
    assert out[120, 160] == 0


def test_new_target_isolated_candidate_pixels(chip):
    """Isolated candidate pixels have no skeleton edges: no road is added and nothing fails."""
    _, base, valid = chip
    prob = np.zeros((200, 200), np.float32)
    prob[120, 20] = prob[130, 40] = prob[140, 60] = 0.95
    out = new_target(prob, base, valid, **PARAMS)
    assert (out[120, 20], out[130, 40], out[140, 60]) == (IGNORE, IGNORE, IGNORE)
    assert (out == 1).sum() == (base == 1).sum()
