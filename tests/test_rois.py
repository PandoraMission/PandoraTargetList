# Standard library
import json

# Third-party
import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table

# First-party/Local
import pandoratargetlist.rois as rois_module
import pandoratargetlist.targets as targets_module
from pandoratargetlist import Target
from pandoratargetlist.rois import select_roi_coordinates


def test_target_generates_roi_metadata(monkeypatch):
    target = Target.__new__(Target)
    target.category = "primary-exoplanet"
    target.info = {
        "RA": 12.0,
        "DEC": -20.0,
        "pm_RA": 1.2,
        "pm_DEC": -3.4,
        "Coordinate Epoch": "J2016.0",
    }
    expected_coords = [[12.1, -20.1], [12.2, -20.2]]
    call_args = {}

    def fake_select_roi_coordinates(**kwargs):
        call_args.update(kwargs)
        return expected_coords, "J2026.5"

    monkeypatch.setattr(
        targets_module, "select_roi_coordinates", fake_select_roi_coordinates
    )

    target.get_rois()

    assert call_args == {
        "ra": 12.0,
        "dec": -20.0,
        "pm_ra": 1.2,
        "pm_dec": -3.4,
        "coordinate_epoch": "J2016.0",
    }
    assert target.info["ROI_coord"] == expected_coords
    assert target.info["ROI_coord_epoch"] == "J2026.5"
    assert target.info["numPredefinedStarRois"] == 2
    assert target.info["StarRoiDetMethod"] == 1


def test_target_keeps_valid_rois_without_query(monkeypatch):
    target = Target.__new__(Target)
    target.category = "primary-exoplanet"
    target.info = {
        "RA": 12.0,
        "DEC": -20.0,
        "StarRoiDetMethod": 2,
        "numPredefinedStarRois": 0,
        "ROI_coord_epoch": "J2026.5",
        "ROI_coord": [[12.1, -20.1]],
    }

    def fail_if_called(**kwargs):
        raise AssertionError("existing ROI coordinates should be preserved")

    monkeypatch.setattr(
        targets_module, "select_roi_coordinates", fail_if_called
    )

    target.get_rois()
    assert target.info["ROI_coord"] == [[12.1, -20.1]]
    assert target.info["StarRoiDetMethod"] == 1
    assert target.info["numPredefinedStarRois"] == 1


def test_target_overwrite_regenerates_rois(monkeypatch):
    target = Target.__new__(Target)
    target.category = "primary-exoplanet"
    target.info = {
        "RA": 12.0,
        "DEC": -20.0,
        "StarRoiDetMethod": 1,
        "numPredefinedStarRois": 1,
        "ROI_coord_epoch": "J2026.5",
        "ROI_coord": [[12.1, -20.1]],
    }
    expected_coords = [[12.0, -20.0]]
    monkeypatch.setattr(
        targets_module,
        "select_roi_coordinates",
        lambda **_kwargs: (expected_coords, "J2026.5"),
    )

    target.get_rois(overwrite=True)

    assert target.info["ROI_coord"] == expected_coords
    assert target.info["numPredefinedStarRois"] == 1


def test_non_primary_target_gets_predefined_rois(monkeypatch):
    target = Target.__new__(Target)
    target.category = "secondary-exoplanet"
    target.info = {"RA": 12.0, "DEC": -20.0}
    expected_coords = [[12.0, -20.0]]

    monkeypatch.setattr(
        targets_module,
        "select_roi_coordinates",
        lambda **_kwargs: (expected_coords, "J2026.5"),
    )

    target.get_rois()

    assert target.info["StarRoiDetMethod"] == 1
    assert target.info["numPredefinedStarRois"] == 1
    assert target.info["ROI_coord"] == expected_coords
    assert target.info["ROI_coord_epoch"] == "J2026.5"


def test_save_enforces_roi_fields_for_every_category(monkeypatch, tmp_path):
    target = Target.__new__(Target)
    target.name = "Example"
    target.category = "secondary-standard"
    target.author = "test"
    target.dirpath = str(tmp_path)
    target.filepath = str(tmp_path / "target.json")
    target.info = {"RA": 12.0, "DEC": -20.0}
    expected_coords = [[12.0, -20.0]]

    monkeypatch.setattr(
        targets_module,
        "select_roi_coordinates",
        lambda **_kwargs: (expected_coords, "J2026.5"),
    )

    target.save()

    with open(target.filepath) as target_file:
        saved = json.load(target_file)
    assert saved["StarRoiDetMethod"] == 1
    assert saved["numPredefinedStarRois"] == len(saved["ROI_coord"]) == 1
    assert saved["ROI_coord"] == expected_coords
    assert saved["ROI_coord_epoch"] == "J2026.5"


def test_roi_selection_filters_crowded_stars_and_sorts_by_brightness(
    monkeypatch,
):
    target_coordinate = SkyCoord(ra=10 * u.deg, dec=0 * u.deg)
    crowded = target_coordinate.directional_offset_by(
        90 * u.deg, 40 * u.arcsec
    )
    fainter = target_coordinate.directional_offset_by(
        90 * u.deg, 100 * u.arcsec
    )
    brighter = target_coordinate.directional_offset_by(
        90 * u.deg, 180 * u.arcsec
    )
    stars = Table(
        rows=[
            (1, crowded.ra.deg, crowded.dec.deg, 0, 0, 0, 0, 8.0),
            (2, fainter.ra.deg, fainter.dec.deg, 0, 0, 0, 0, 12.0),
            (3, brighter.ra.deg, brighter.dec.deg, 0, 0, 0, 0, 10.0),
        ],
        names=[
            "source_id",
            "ra",
            "dec",
            "pmra",
            "pmdec",
            "parallax",
            "radial_velocity",
            "phot_bp_mean_mag",
        ],
    )
    monkeypatch.setattr(rois_module, "query_gaia_stars", lambda *_args: stars)
    monkeypatch.setattr(
        rois_module, "query_target_astrometry", lambda *_args: (None, None)
    )

    coords, epoch = select_roi_coordinates(
        ra=10.0,
        dec=0.0,
        pm_ra=0.0,
        pm_dec=0.0,
        coordinate_epoch="J2016.0",
    )

    assert len(coords) == 3
    assert coords[0] == [10.0, 0.0]
    np.testing.assert_allclose(coords[1], [brighter.ra.deg, brighter.dec.deg])
    np.testing.assert_allclose(coords[2], [fainter.ra.deg, fainter.dec.deg])
    assert epoch == "J2026.5"


def test_roi_selection_never_returns_more_than_nine_coordinates(monkeypatch):
    target = SkyCoord(ra=10 * u.deg, dec=0 * u.deg)
    stars = Table(
        rows=[
            (
                index,
                star.ra.deg,
                star.dec.deg,
                0,
                0,
                0,
                0,
                10.0 + index,
            )
            for index, angle in enumerate(range(0, 360, 40))
            for star in [
                target.directional_offset_by(angle * u.deg, 160 * u.arcsec)
            ]
        ],
        names=[
            "source_id",
            "ra",
            "dec",
            "pmra",
            "pmdec",
            "parallax",
            "radial_velocity",
            "phot_bp_mean_mag",
        ],
    )
    monkeypatch.setattr(rois_module, "query_gaia_stars", lambda *_args: stars)
    monkeypatch.setattr(
        rois_module, "query_target_astrometry", lambda *_args: (None, None)
    )

    coords, _ = select_roi_coordinates(
        ra=10.0,
        dec=0.0,
        pm_ra=0.0,
        pm_dec=0.0,
        coordinate_epoch="J2016.0",
    )

    assert len(coords) == 9
