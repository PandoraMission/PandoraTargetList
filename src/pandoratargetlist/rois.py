"""ROI coordinate selection from the Gaia DR3 catalog."""

# Standard library
import math
import warnings

# Third-party
import astropy.units as u
from astropy.coordinates import Distance, SkyCoord
from astropy.time import Time
from erfa import ErfaWarning

PLATE_SCALE = 0.789
DETECTOR_SIZE = 1280
ROI_SIZE = 50
ROI_HALF_DIAGONAL = ROI_SIZE * PLATE_SCALE * math.sqrt(2) / 2
QUERY_RADIUS = (DETECTOR_SIZE * PLATE_SCALE / 2) - ROI_HALF_DIAGONAL
MIN_SEPARATION_ARCSEC = math.sqrt(2) * ROI_SIZE * PLATE_SCALE
GAIA_EPOCH = 2016.0
DEFAULT_TARGET_EPOCH_BJD = 2461222.5
TARGET_EPOCH = Time(DEFAULT_TARGET_EPOCH_BJD, format="jd", scale="tdb").jyear
BP_MAG_MIN = 7.0
BP_MAG_MAX = 16.5


def _finite_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _parse_epoch(epoch):
    if epoch is None:
        return GAIA_EPOCH
    if isinstance(epoch, str):
        epoch = epoch.removeprefix("J")
    parsed_epoch = _finite_float(epoch)
    if parsed_epoch is None:
        raise ValueError(f"Invalid coordinate epoch: {epoch!r}")
    return parsed_epoch


def _apply_proper_motion(
    ra,
    dec,
    pm_ra,
    pm_dec,
    epoch_start,
    epoch_end,
    parallax=None,
    radial_velocity=None,
):
    pm_ra = _finite_float(pm_ra)
    pm_dec = _finite_float(pm_dec)
    if pm_ra is None and pm_dec is None:
        return float(ra), float(dec)

    coordinate_kwargs = {
        "ra": float(ra) * u.deg,
        "dec": float(dec) * u.deg,
        "pm_ra_cosdec": (pm_ra or 0.0) * u.mas / u.yr,
        "pm_dec": (pm_dec or 0.0) * u.mas / u.yr,
        "obstime": Time(epoch_start, format="jyear"),
        "frame": "icrs",
    }

    parallax = _finite_float(parallax)
    if parallax is not None and parallax > 0:
        coordinate_kwargs["distance"] = Distance(
            parallax=parallax * u.mas, allow_negative=True
        )
        radial_velocity = _finite_float(radial_velocity)
        if radial_velocity is not None:
            coordinate_kwargs["radial_velocity"] = radial_velocity * u.km / u.s

    coordinate = SkyCoord(**coordinate_kwargs)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=ErfaWarning,
            message=".*distance overridden.*",
        )
        corrected = coordinate.apply_space_motion(
            new_obstime=Time(epoch_end, format="jyear")
        )
    return corrected.ra.deg, corrected.dec.deg


def query_target_astrometry(ra, dec):
    """Return Gaia parallax and radial velocity for a close target match."""
    # Third-party
    from astroquery.gaia import Gaia

    query = f"""
        SELECT ra, dec, parallax, radial_velocity
        FROM gaiadr3.gaia_source
        WHERE CONTAINS(
            POINT('ICRS', ra, dec),
            CIRCLE('ICRS', {ra}, {dec}, {5 / 3600})
        ) = 1
    """
    results = Gaia.launch_job(query).get_results()
    target_coordinate = SkyCoord(
        ra=float(ra) * u.deg, dec=float(dec) * u.deg, frame="icrs"
    )
    closest_match = None
    closest_separation = float("inf")
    for star in results:
        star_ra = _finite_float(star["ra"])
        star_dec = _finite_float(star["dec"])
        if star_ra is None or star_dec is None:
            continue
        candidate = SkyCoord(
            ra=star_ra * u.deg, dec=star_dec * u.deg, frame="icrs"
        )
        separation = target_coordinate.separation(candidate).arcsec
        if separation < closest_separation:
            closest_match = star
            closest_separation = separation

    if closest_match is None or closest_separation >= 2.0:
        return None, None
    return closest_match["parallax"], closest_match["radial_velocity"]


def query_gaia_stars(ra, dec, radius_arcsec):
    """Query Gaia DR3 for stars suitable for predefined ROIs."""
    # Third-party
    from astroquery.gaia import Gaia

    radius_degrees = radius_arcsec / 3600
    query = f"""
        SELECT source_id, ra, dec, pmra, pmdec, parallax, radial_velocity,
               phot_bp_mean_mag
        FROM gaiadr3.gaia_source
        WHERE CONTAINS(
            POINT('ICRS', ra, dec),
            CIRCLE('ICRS', {ra}, {dec}, {radius_degrees})
        ) = 1
        AND phot_bp_mean_mag > {BP_MAG_MIN}
        AND phot_bp_mean_mag < {BP_MAG_MAX}
        AND pmra IS NOT NULL
        AND pmdec IS NOT NULL
    """
    results = Gaia.launch_job(query).get_results()
    return results


def select_roi_coordinates(
    ra,
    dec,
    pm_ra,
    pm_dec,
    coordinate_epoch,
    target_epoch=TARGET_EPOCH,
):
    """Return up to nine ROI coordinates, including the target, at target_epoch."""
    ra = _finite_float(ra)
    dec = _finite_float(dec)
    if ra is None or dec is None or not -90 <= dec <= 90:
        raise ValueError("Finite target RA and valid target DEC are required.")

    target_epoch = _finite_float(target_epoch)
    if target_epoch is None:
        raise ValueError("A finite target epoch is required.")

    target_parallax, target_radial_velocity = query_target_astrometry(ra, dec)
    target_ra, target_dec = _apply_proper_motion(
        ra,
        dec,
        pm_ra,
        pm_dec,
        _parse_epoch(coordinate_epoch),
        target_epoch,
        parallax=target_parallax,
        radial_velocity=target_radial_velocity,
    )
    target_coordinate = SkyCoord(
        ra=target_ra * u.deg, dec=target_dec * u.deg, frame="icrs"
    )
    gaia_stars = query_gaia_stars(target_ra, target_dec, QUERY_RADIUS)

    candidates = []
    for star in gaia_stars:
        star_ra = _finite_float(star["ra"])
        star_dec = _finite_float(star["dec"])
        star_pm_ra = _finite_float(star["pmra"])
        star_pm_dec = _finite_float(star["pmdec"])
        bp_magnitude = _finite_float(star["phot_bp_mean_mag"])
        if (
            star_ra is None
            or star_dec is None
            or star_pm_ra is None
            or star_pm_dec is None
            or bp_magnitude is None
        ):
            continue

        candidate_ra, candidate_dec = _apply_proper_motion(
            star_ra,
            star_dec,
            star_pm_ra,
            star_pm_dec,
            GAIA_EPOCH,
            target_epoch,
            parallax=star["parallax"],
            radial_velocity=star["radial_velocity"],
        )
        candidate = SkyCoord(
            ra=candidate_ra * u.deg,
            dec=candidate_dec * u.deg,
            frame="icrs",
        )
        separation = target_coordinate.separation(candidate).arcsec
        if separation <= QUERY_RADIUS:
            candidates.append(
                (bp_magnitude, candidate_ra, candidate_dec, candidate)
            )

    candidates.sort(key=lambda candidate: candidate[0])
    selected = [(target_ra, target_dec)]
    selected_coordinates = [target_coordinate]

    for _, candidate_ra, candidate_dec, candidate in candidates:
        if len(selected) >= 9:
            break
        nearest_selected = min(
            candidate.separation(selected_coordinate).arcsec
            for selected_coordinate in selected_coordinates
        )
        if nearest_selected < MIN_SEPARATION_ARCSEC:
            continue
        selected.append((candidate_ra, candidate_dec))
        selected_coordinates.append(candidate)

    return [
        list(coordinate) for coordinate in selected
    ], f"J{target_epoch:.1f}"
