import json
from pathlib import Path

import pytest

from geo_similarity import compare_geojson

REFERENCE = Path(__file__).parent.parent / "src/evals/street-closures/reference.geojson"

LON, LAT = -77.03, 38.89
M_LAT = 1 / 110574.0
LON_PER_M = 1 / (111320.0 * 0.7775)


def fc(*lines):
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": {"type": "LineString", "coordinates": [list(p) for p in line]},
            }
            for line in lines
        ],
    }


def street(offset_m=0.0, length_m=1000.0):
    """An east-west street, shifted north by offset_m."""
    y = LAT + offset_m * M_LAT
    return [(LON, y), (LON + length_m * LON_PER_M, y)]


def test_identical_lines_score_one():
    a = fc(street())
    r = compare_geojson(a, a)
    assert r["precision"] == pytest.approx(1)
    assert r["recall"] == pytest.approx(1)
    assert r["f1"] == pytest.approx(1)


def test_small_shift_within_tolerance_still_matches():
    r = compare_geojson(fc(street(10)), fc(street()), tolerance_m=25)
    assert r["f1"] == pytest.approx(1)


def test_shift_beyond_tolerance_scores_zero():
    r = compare_geojson(fc(street(100)), fc(street()), tolerance_m=25)
    assert r["f1"] == 0


def test_candidate_covering_half_the_reference_has_half_recall():
    r = compare_geojson(fc(street(length_m=500)), fc(street(length_m=1000)))
    assert r["precision"] == pytest.approx(1, abs=0.03)
    assert r["recall"] == pytest.approx(0.5, abs=0.03)
    assert r["f1"] == pytest.approx(2 / 3, abs=0.03)


def test_extra_lines_lower_precision_but_not_recall():
    cand = fc(street(), street(offset_m=500))
    r = compare_geojson(cand, fc(street()))
    assert r["recall"] == pytest.approx(1)
    assert r["precision"] == pytest.approx(0.5, abs=0.03)


def test_empty_or_invalid_candidate_scores_zero():
    ref = fc(street())
    for cand in (fc(), {"type": "FeatureCollection", "features": []}, None, {}, "nope"):
        r = compare_geojson(cand, ref)
        assert r["precision"] == 0 and r["recall"] == 0 and r["f1"] == 0


def test_multilinestring_and_polygon_boundaries_count():
    multi = {
        "type": "Feature",
        "properties": {},
        "geometry": {"type": "MultiLineString", "coordinates": [street(0, 500), street(0, 1000)]},
    }
    assert compare_geojson(multi, fc(street(0, 1000)))["recall"] == pytest.approx(1)

    x0, x1, y0, y1 = LON, LON + 1000 * LON_PER_M, LAT, LAT + 20 * M_LAT
    poly = {
        "type": "Polygon",
        "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
    }
    assert compare_geojson(poly, fc(street()))["recall"] == pytest.approx(1, abs=0.03)


def test_points_and_malformed_features_are_ignored():
    mixed = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [LON, LAT]}},
            {"type": "Feature", "properties": {}, "geometry": None},
            {"type": "Feature", "properties": {}},
            {"type": "Feature", "properties": {}, "geometry": {"type": "LineString", "coordinates": [[LON, LAT]]}},
            fc(street())["features"][0],
        ],
    }
    r = compare_geojson(mixed, fc(street()))
    assert r["f1"] == pytest.approx(1)


def test_result_reports_lengths_in_meters():
    r = compare_geojson(fc(street(length_m=500)), fc(street(length_m=1000)))
    assert r["candidate_length_m"] == pytest.approx(500, rel=0.02)
    assert r["reference_length_m"] == pytest.approx(1000, rel=0.02)


@pytest.mark.skipif(not REFERENCE.exists(), reason="reference.geojson not present")
class TestAgainstRealReference:
    def setup_method(self):
        self.ref = json.loads(REFERENCE.read_text())

    def test_reference_matches_itself(self):
        assert compare_geojson(self.ref, self.ref)["f1"] == pytest.approx(1)

    def test_dropping_a_quarter_of_the_lines_lowers_recall_only(self):
        feats = self.ref["features"]
        kept = {"type": "FeatureCollection", "features": feats[: int(len(feats) * 0.75)]}
        r = compare_geojson(kept, self.ref)
        assert r["precision"] == pytest.approx(1)
        assert 0.4 < r["recall"] < 0.95

    def test_shifting_the_whole_reference_far_away_destroys_the_match(self):
        dx, dy = 400 * LON_PER_M, 400 * M_LAT
        moved = json.loads(json.dumps(self.ref))
        for f in moved["features"]:
            f["geometry"]["coordinates"] = [[x + dx, y + dy] for x, y in f["geometry"]["coordinates"]]
        assert compare_geojson(moved, self.ref)["f1"] < 0.3
