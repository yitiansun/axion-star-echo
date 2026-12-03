import numpy as np
from astropy import units as u

from ase import sensitivity as sens
from ase.source import CAS_A, CYG_A
from ase.telescope import SKA1


def test_dndx_linear_at_large_x():
    """R_e ~ x: per-encounter area ~ x^2 times N_obs ~ 1/x gives dN/dx ~ x."""
    n = CAS_A.dndx(np.array([1e4, 1e5]) * u.AU, 1e-5 * u.eV, axion='ALP').value
    assert np.isclose(np.log10(n[1] / n[0]), 1, atol=0.02)


def test_limit_weakens_with_p_and_respects_mass_range():
    nu_s = np.array([500, 3000]) * u.MHz  # QCD f_star table ends below 3 GHz
    limits = sens.scan_gagg_limit_distant(CAS_A, SKA1, nu_s, p_s=np.array([1e-3, 0.1, 0.95]), axions=('ALP', 'QCD'))
    g_alp = limits['ALP']
    # non-decreasing: below x_best the limit is clamped, so small p can tie
    assert np.all(np.diff(g_alp, axis=0) >= 0) and np.all(g_alp[-1] > g_alp[0])
    assert np.isfinite(limits['QCD'][0, 0]) and np.isnan(limits['QCD'][0, 1])


def test_regression(regression):
    x = np.geomspace(1, 1e5, 7) * u.AU
    nu_s = np.array([300, 1000, 3000]) * u.MHz
    arrays = {}
    for src in [CAS_A, CYG_A]:
        limits = sens.scan_gagg_limit_distant(src, SKA1, nu_s, p_s=np.array([1e-3, 0.1, 0.95]), axions=('QCD', 'ALP'))
        for axion in ['QCD', 'ALP']:
            arrays[f"{src.name}_dndx_{axion}"] = src.dndx(x, 3e-6 * u.eV, axion=axion).value
            arrays[f"{src.name}_g_{axion}"] = limits[axion]
    regression('distant', **arrays)
