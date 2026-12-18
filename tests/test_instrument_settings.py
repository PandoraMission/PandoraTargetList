import pytest

from pandoratargetlist.targets import Target


def test_instrument_settings_use_defaults_without_calculating(monkeypatch):
    target = Target.__new__(Target)
    target.info = {}

    def fail_if_calculated(*args, **kwargs):
        pytest.fail("Instrument calculations should be opt-in")

    monkeypatch.setattr(
        "pandoratargetlist.targets.load_psf_model", fail_if_calculated
    )

    target.get_instrument_settings()

    assert target.info["VDA Setting"] == "coadd_50"
    assert target.info["NIRDA Setting"] == "fowler_4"


@pytest.mark.parametrize(
    ("detector", "expected_error"),
    [
        ("VISDA", "Bmag is necessary"),
        ("NIRDA", "Jmag and Teff"),
    ],
)
def test_instrument_settings_calculation_is_opt_in(detector, expected_error):
    target = Target.__new__(Target)
    target.info = {}

    with pytest.raises(ValueError, match=expected_error):
        target.get_instrument_settings(
            detector=[detector], calculate_settings=True
        )
