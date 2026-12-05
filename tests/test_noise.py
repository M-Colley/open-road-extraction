import math

import numpy as np
import pytest
import shapely

from orx.data.noise import (
    chip_medians,
    chip_of,
    nearest_distance,
    nearest_vector,
    sample_points,
)


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ORX_ROOT", str(tmp_path / "repo"))


def test_chip_of():
    boxes = np.array([shapely.box(0, 0, 10, 10), shapely.box(10, 0, 20, 10)], dtype=object)
    pts = shapely.points([(5, 5), (15, 5), (10, 5), (50, 50)])
    owner = chip_of(pts, boxes)
    assert owner[:2].tolist() == [0, 1]
    assert owner[2] in (0, 1)  # on the shared edge: one of both
    assert owner[3] == -1
    assert chip_of(np.empty(0, dtype=object), boxes).shape == (0,)
    assert (chip_of(pts, np.empty(0, dtype=object)) == -1).all()


def test_chip_medians():
    owner = np.array([0, 0, 0, 1, 1, -1, 0])
    d = np.array([1.0, 2.0, 3.0, 4.0, np.inf, 9.0, np.inf])
    v = np.array([[1, 0], [2, 0], [3, 0], [0, -4], [np.nan, np.nan], [9, 9], [np.nan, np.nan]])
    out = chip_medians(owner, d, v, n_chips=3)
    assert out["matched"].tolist() == [3, 1, 0]
    assert out["offset_median_m"].iloc[:2].tolist() == [2.0, 4.0]
    assert out["shift_east_m"].iloc[:2].tolist() == [2.0, 0.0]
    assert out["shift_north_m"].iloc[:2].tolist() == [0.0, -4.0]
    assert out.iloc[2, 1:].isna().all()


def test_sample_points():
    lines = np.array(
        [
            shapely.LineString([(0, 0), (10, 0)]),
            shapely.LineString([(0, 5), (25, 5)]),
            shapely.LineString([(0, 9), (0, 9.5)]),  # shorter than one step
        ],
        dtype=object,
    )
    pts, piece = sample_points(lines, 4.0)
    lengths = [10, 25, 0.5]
    n = [math.ceil(length / 4.0) for length in lengths]
    assert len(pts) == len(piece) == sum(n) == 3 + 7 + 1
    assert piece.sum() == pytest.approx(sum(lengths))
    assert piece.max() <= 4.0 + 1e-9
    # points sit at piece centres on their line
    assert shapely.get_x(pts[0]) == pytest.approx(10 / 3 / 2)
    assert shapely.get_y(pts[3]) == pytest.approx(5.0)


def test_sample_points_empty():
    pts, piece = sample_points(np.empty(0, dtype=object), 1.0)
    assert len(pts) == 0 and len(piece) == 0


def test_nearest_distance():
    ref = np.array([shapely.LineString([(0, 2), (10, 2)])], dtype=object)
    pts = np.array([shapely.Point(x, 0) for x in (1, 5, 9)], dtype=object)
    assert nearest_distance(pts, ref, 5.0) == pytest.approx([2, 2, 2])
    assert np.isinf(nearest_distance(pts, ref, 1.0)).all()
    far = np.array([shapely.Point(5, 50)], dtype=object)
    assert np.isinf(nearest_distance(far, ref, 5.0)).all()


def test_nearest_distance_takes_nearest_of_many():
    ref = np.array(
        [shapely.LineString([(0, 2), (10, 2)]), shapely.LineString([(0, -1), (10, -1)])],
        dtype=object,
    )
    pts = np.array([shapely.Point(5, 0)], dtype=object)
    assert nearest_distance(pts, ref, 5.0) == pytest.approx([1.0])


def test_nearest_vector():
    ref = np.array([shapely.LineString([(0, 0), (10, 0)])], dtype=object)
    pts = np.array([shapely.Point(2, 3), shapely.Point(5, -1), shapely.Point(4, 0)], dtype=object)
    pts = np.append(pts, shapely.Point(50, 50))
    d, v = nearest_vector(pts, ref, 5.0)
    assert d[:3] == pytest.approx([3, 1, 0])
    assert v[:3] == pytest.approx(np.array([[0, -3], [0, 1], [0, 0]]))
    assert np.isinf(d[3]) and np.isnan(v[3]).all()


def test_nearest_vector_matches_nearest_distance():
    ref = np.array(
        [shapely.LineString([(0, 2), (10, 2)]), shapely.LineString([(0, -1), (10, -1)])],
        dtype=object,
    )
    pts = np.array([shapely.Point(x, y) for x, y in [(5, 0), (5, 0.8), (1, 9)]], dtype=object)
    d, v = nearest_vector(pts, ref, 5.0)
    assert d == pytest.approx(nearest_distance(pts, ref, 5.0))
    assert v[:2] == pytest.approx(np.array([[0, -1], [0, 1.2]]))
    assert np.hypot(*v[:2].T) == pytest.approx(d[:2])


def test_nearest_vector_empty():
    pts = np.array([shapely.Point(0, 0)], dtype=object)
    d, v = nearest_vector(pts, np.empty(0, dtype=object), 5.0)
    assert np.isinf(d).all() and np.isnan(v).all() and v.shape == (1, 2)


def test_nearest_distance_empty():
    pts = np.array([shapely.Point(0, 0)], dtype=object)
    assert np.isinf(nearest_distance(pts, np.empty(0, dtype=object), 5.0)).all()
    assert len(nearest_distance(np.empty(0, dtype=object), pts, 5.0)) == 0
