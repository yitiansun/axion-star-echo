import numpy as np
from astropy import units as u

from ase import physics as phys, phase_space, sensitivity as sens
from ase.source import SUN
from ase.telescope import SKA1, SKA2


def test_small_x_phase_space_is_solar_cone():
    """Nearby, the image barely moves and the FOV holds it: area = Omega_sun x^2."""
    x_perp = 5.0
    area = phase_space.gaussian_v_integral(phys.v_bulk_mag_over_c * phys.vhat_bulk, phys.sigma_v_over_c,
                                        x_perp, 0.0, np.deg2rad(5))
    assert np.isclose(area, phys.Omega_sun * x_perp**2, rtol=1e-2)


def test_gagg_scales_linearly_with_distance():
    """S_e ~ x^-2 and g ~ S_e^-1/2, for an unresolved star."""
    g = sens.gagg_limit(1e-5 * u.eV, np.array([300, 600]) * u.AU, SUN, SKA1, sens.T_OBS_SUN, axion='ALP')
    assert np.isclose(g[1] / g[0], 2, rtol=1e-6)


def test_limit_weakens_with_p():
    """Analytic focused-range N(x); a larger p needs a farther star, so a larger g."""
    x = np.geomspace(1e-2, 1e6, 200)
    n_ref = phys.n_star_ref.to(u.AU**-3).value * phys.Omega_sun * x**3 / 3 * 3650
    limits = sens.scan_gagg_limit_ref(x * u.AU, n_ref[:, None], lambda *args: sens.T_OBS_SUN,
                                      SUN, SKA1, np.array([1000]) * u.MHz)
    assert np.all(np.diff(limits['ALP'][:, 0]) > 0)


def test_regression(regression):
    """Phase space and limits on a coarse grid, over 12 days of the year."""
    psi = phase_space.PointingPhaseSpace(
        SKA1, xds_min=1, xds_max=1e6, n_xds=60, thetai_s=np.deg2rad([0, 15]),
        nu_s=np.array([400, 1000]) * u.MHz, avintg_kwargs=dict(n_x=16, n_yz=32),
    )
    psi.phi_earth_s = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    psi.evaluate()
    limits = {
        (i_thetai, tel.name.lower()): sens.scan_gagg_limit_ref(
            psi.xd_s * u.AU, psi.n_ref[:, i_thetai, :], lambda *args: sens.T_OBS_SUN, SUN, tel, psi.nu_s)
        for i_thetai in range(2) for tel in [SKA1, SKA2]
    }
    regression('sun', dndx_ref=psi.dndx_ref, **{
        f"{axion}_{i_thetai}_{ska}": lim[axion] for (i_thetai, ska), lim in limits.items() for axion in sens.AXIONS
    })
