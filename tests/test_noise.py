import math

import numpy as np
import pytest
import shapely

from orx.data.noise import nearest_distance, sample_points


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ORX_ROOT", str(tmp_path / "repo"))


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


def test_nearest_distance_empty():
    pts = np.array([shapely.Point(0, 0)], dtype=object)
    assert np.isinf(nearest_distance(pts, np.empty(0, dtype=object), 5.0)).all()
    assert len(nearest_distance(np.empty(0, dtype=object), pts, 5.0)) == 0
