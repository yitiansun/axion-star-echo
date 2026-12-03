import dataclasses

import numpy as np
from astropy import units as u

from ase import physics as phys, phase_space, sensitivity as sens
from ase.source import SUN
from ase.telescope import CHIME, CHORD, CHORD_ZENITH


def _phase_space(xds_min, xds_max, nu_s):
    dps = phase_space.DriftScanPhaseSpace(CHORD, nu_s, xds_min=xds_min, xds_max=xds_max, n_xds=10, n_night=4, n_year=1)
    dps.evaluate()
    return dps


def test_small_x_phase_space_is_solar_cone():
    """Nearby, every image sits at the antisolar point, inside any strip."""
    dps = _phase_space(1.5, 5, [700] * u.MHz)
    expected = phys.n_star_ref.to(u.AU**-3).value * phys.Omega_sun * dps.xd_s**2 * 4
    assert np.allclose(dps.dndx_ref[:, 0], expected, rtol=1e-2)


def test_wider_strip_sees_more():
    """CHORD's strip is wider at lower nu."""
    dps = _phase_space(1e3, 1e4, [700, 400] * u.MHz)
    assert np.all(dps.dndx_ref[:, 1] >= dps.dndx_ref[:, 0])
    assert np.all(dps.dndx_ref[:, 1] > 0)


def test_gagg_scales_with_transit_time():
    """S/N ~ t^1/2, so g ~ t^-1/4."""
    slow = dataclasses.replace(CHIME, fwhm_ew=lambda nu: 2 * CHIME.fwhm_ew(nu))
    m_a, x = 3e-6 * u.eV, 300 * u.AU
    g = [sens.gagg_limit(m_a, x, SUN, tel, tel.t_transit(phys.nu_from_m_a(m_a)), axion='ALP') for tel in [CHIME, slow]]
    assert np.isclose(g[1] / g[0], 2**-0.25, rtol=1e-6)


def test_gagg_scales_with_channel_width():
    """S/N ~ dnu^-1/2, so g ~ dnu^1/4."""
    wide = dataclasses.replace(CHIME, dnu=lambda nu: 4 * CHIME.dnu(nu))
    m_a, x = 3e-6 * u.eV, 300 * u.AU
    g = [sens.gagg_limit(m_a, x, SUN, tel, tel.t_transit(phys.nu_from_m_a(m_a)), axion='ALP') for tel in [CHIME, wide]]
    assert np.isclose(g[1] / g[0], 4**0.25, rtol=1e-6)


def test_regression(regression):
    nu_s = np.array([400, 700]) * u.MHz
    dps = {}
    for tel in [CHIME, CHORD, CHORD_ZENITH]:
        dps[tel.name] = phase_space.DriftScanPhaseSpace(tel, nu_s, xds_min=1, xds_max=1e6, n_xds=60, n_night=12)
        dps[tel.name].evaluate()
    limits = {
        tel.name: sens.scan_gagg_limit_ref(dps[tel.name].xd_s * u.AU, dps[tel.name].n_ref,
                                           lambda x, m_a, axion, tel=tel: tel.t_transit(phys.nu_from_m_a(m_a)),
                                           SUN, tel, nu_s)
        for tel in [CHIME, CHORD, CHORD_ZENITH]
    }
    regression('driftscan', dndx_chime=dps['CHIME'].dndx_ref, dndx_chord=dps['CHORD'].dndx_ref,
               dndx_chord_zenith=dps['CHORD-zenith'].dndx_ref,
               **{f"{tel}_{axion}": lim[axion] for tel, lim in limits.items() for axion in sens.AXIONS})
