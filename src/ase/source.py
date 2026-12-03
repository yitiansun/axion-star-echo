from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord, GeocentricTrueEcliptic

from ase import DATA_DIR
from ase import physics as phys
from ase.utils import loglog_interp


class Sun:

    def __init__(self):
        self.name = 'Sun'
        self.theta_s = 2 * phys.ang_r_sun # [rad]
        nu, flux = np.loadtxt(DATA_DIR / "flux_sun.txt", delimiter=" ", unpack=True) # [MHz], [Jy]
        self._S_sun_interp = loglog_interp(nu, flux)

    @property
    def Omega_s(self):
        return np.pi * (self.theta_s / 2) ** 2

    def flux(self, nu):
        return self._S_sun_interp(nu.to(u.MHz).value) * u.Jy

    def I_bar(self, nu):
        return self.flux(nu) / self.Omega_s


SUN = Sun()


@dataclass(frozen=True)
class DistantSource:

    name: str
    theta_s: float  # [rad]
    flux_a_coeffs: tuple # flux fitting coefficients
    l:  float
    b: float
    nu_min: float = 1 * u.MHz
    nu_max: float = 100 * u.GHz
    night_fraction: float = 0.5 # fraction of the year the antipode is within 90 deg of the anti-solar point

    @property
    def Omega_s(self):
        return np.pi * (self.theta_s / 2) ** 2

    @property
    def antipode_hat(self):
        """Unit vector toward the source antipode, in the ecliptic frame used
        by `physics.vhat_bulk` (equinox on the x-axis, Earth's orbit in z = 0).
        """
        coord = SkyCoord(l=self.l, b=self.b, unit='rad', frame='galactic')
        eqc = coord.transform_to(GeocentricTrueEcliptic)
        lon, lat = eqc.lon.rad, eqc.lat.rad
        n_src = np.array([np.cos(lon) * np.cos(lat),
                          np.sin(lon) * np.cos(lat),
                          np.sin(lat)])
        return - n_src

    @property
    def v_perp(self):
        """Bulk speed perpendicular to the LOS."""
        cos_theta = np.dot(phys.vhat_bulk, self.antipode_hat)
        return phys.v_bulk_mag * np.sqrt(1 - cos_theta ** 2)

    def flux(self, nu):
        """Flux density. (Perley Butler 2017)."""
        log10_nu = np.log10(nu.to(u.GHz).value)
        log10_flux = sum(a * log10_nu ** i for i, a in enumerate(self.flux_a_coeffs))
        return 10 ** log10_flux * u.Jy

    def I_bar(self, nu):
        return self.flux(nu) / self.Omega_s

    def R_echo(self, x_d, m_a, axion=None):
        """Radius of the echo intercept region [AU], R_e = R_star + x_d * theta_s / 2."""
        return phys.R_star(m_a, axion=axion).to(u.AU) + x_d * self.theta_s / 2

    def t_cross(self, x_d, m_a, axion=None):
        """Duration of a single encounter, taken at its maximum 2 R_e / v_perp."""
        return (2 * self.R_echo(x_d, m_a, axion=axion) / self.v_perp).to(u.day)

    def dndx(self, x_d, m_a, axion=None, T=10 * u.yr):
        """Number of observable axion stars per unit distance, over the campaign."""
        n_independent_obs = (self.night_fraction * T / self.t_cross(x_d, m_a, axion=axion)).to(1)
        R_e = self.R_echo(x_d, m_a, axion=axion)
        return (n_independent_obs * phys.n_star(m_a, axion=axion) * np.pi * R_e ** 2).to(u.AU ** -1)


CAS_A = DistantSource(
    name = 'Cas A',
    theta_s = (5 * u.arcmin).to(u.rad).value,
    l = np.deg2rad(111.734745),
    b = np.deg2rad(-2.129570),
    flux_a_coeffs = (3.3584, -0.7518, -0.0347, -0.0705), # Perley & Butler 2017 Table 6
    nu_min = 0.2 * u.GHz,
    nu_max = 4   * u.GHz,
)

CYG_A = DistantSource(
    name = 'Cyg A',
    theta_s = (2.3 * u.arcmin).to(u.rad).value,
    l = np.deg2rad(76.18988),
    b = np.deg2rad(5.755388),
    flux_a_coeffs = (3.3498, -1.0022, -0.2246, 0.0227, 0.0425), # Perley & Butler 2017 Table 6
    nu_min = 0.05 * u.GHz,
    nu_max = 12   * u.GHz,
)

DISTANT_SOURCES = {s.name: s for s in [CAS_A, CYG_A]}
