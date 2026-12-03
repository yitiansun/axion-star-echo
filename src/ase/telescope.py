from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
from astropy import units as u
from astropy import constants as c

from ase import DATA_DIR
from ase import physics as phys
from ase.utils import loglog_interp

_sens_SKA1_interp = loglog_interp(*np.loadtxt(DATA_DIR / "SKA-1-sens.txt", delimiter=",", unpack=True)) # [GHz], [m^2/K]
_sens_SKA2_interp = loglog_interp(*np.loadtxt(DATA_DIR / "SKA-2-sens.txt", delimiter=",", unpack=True))

_fov_SKA_interp = loglog_interp(
    np.array([50, 110, 300, 770, 1400, 6700, 12500, 48001]), # [MHz]
    np.array([719.4, 327, 120, 109, 60, 12.5, 6.7, 1.745]) * np.pi / (180 * 60), # [rad]
) # primary beam
_formed_beam_SKA_interp = loglog_interp(
    np.array([50, 69, 96, 132, 183, 253, 350, 480, 650, 890, 1210, 1650, 2250, 3070, 4180, 5700, 7780, 10610, 14460, 19720, 26890, 36670, 48000]), # [MHz]
    np.array([1175, 850, 614, 444, 321, 232, 270.8, 198.6, 145.6, 106.8, 78.3, 57.4, 42.1, 30.9, 22.7, 16.6, 12.2, 8.9, 6.6, 4.8, 3.5, 2.6, 1.96]) * np.pi / (180 * 60 * 60), # [rad]
) # formed beam


@dataclass(frozen=True)
class PointingTelescope:
    """Pointing telescope.

    Args:
        name        (str): telescope name
        sens        (callable nu -> Quantity [m^2/K]): sensitivity A_eff / T_sys
        fov         (callable nu -> [rad]): primary beam FWHM
        formed_beam_width (callable nu -> [rad]): synthesized beam
        dnu         (callable nu -> Quantity [Hz]): channel width
    """
    name: str
    sens: Callable
    fov: Callable
    formed_beam_width: Callable
    dnu: Callable = lambda nu: 1e-6 * nu

SKA1 = PointingTelescope(
    name = 'SKA1',
    sens = lambda nu: _sens_SKA1_interp(nu.to(u.GHz).value) * u.m**2 / u.K,
    fov = lambda nu: _fov_SKA_interp(nu.to(u.MHz).value), # [rad]
    formed_beam_width = lambda nu: _formed_beam_SKA_interp(nu.to(u.MHz).value), # [rad]
)
SKA2 = PointingTelescope(
    name = 'SKA2',
    sens = lambda nu: _sens_SKA2_interp(nu.to(u.GHz).value) * u.m**2 / u.K,
    fov = lambda nu: _fov_SKA_interp(nu.to(u.MHz).value), # [rad]
    formed_beam_width = lambda nu: _formed_beam_SKA_interp(nu.to(u.MHz).value), # [rad]
)


@dataclass(frozen=True)
class DriftScanTelescope:
    """Drift scan telescope

    Args:
        name        (str): telescope name
        nu_min      (Quantity [Hz]): minimum frequency
        nu_max      (Quantity [Hz]): maximum frequency
        eta_A       (float): aperture efficiency
        A_eff       (Quantity [m^2]): collecting area
        T_sys       (Quantity [K]): system temperature
        fwhm_ew     (callable nu -> [rad]): E-W primary beam FWHM, sets the transit time
        fwhm_ns     (callable nu -> [rad]): N-S primary beam FWHM
        fixed_dec   (bool): True if the strip is a fixed dec band [dec_min, dec_max],
              False if it is centered on the antisolar dec with width fwhm_ns(nu)
        l_max       (Quantity): longest baseline, sets the formed beam
        dec_min     (callable nu -> [rad]): minimum declination, only used if fixed_dec is True
        dec_max     (callable nu -> [rad]): maximum declination, only used if fixed_dec is True
        dnu         (callable nu -> Quantity [Hz]): channel width
    """
    name: str
    nu_min: u.Quantity
    nu_max: u.Quantity
    eta_A: float
    A_eff: u.Quantity
    T_sys: u.Quantity
    fwhm_ew: Callable
    fwhm_ns: Callable
    fixed_dec: bool
    l_max: u.Quantity
    dec_min: Callable = None
    dec_max: Callable = None
    dnu: Callable = lambda nu: 1e-6 * nu

    def sens(self, nu):
        """Sensitivity eta_A A_eff / T_sys."""
        return self.eta_A * self.A_eff / self.T_sys

    def t_transit(self, nu):
        """FOV transit time at dec = 0."""
        return self.fwhm_ew(nu) / phys.rot_omega_earth

    def formed_beam_width(self, nu):
        return (c.c / nu / self.l_max).to(1).value # [rad]


# CHIME: four cylinders at DRAO (latitude = 49.3 deg)
# E-W FWHM 2.5 -> 1.3 deg over the frequency band
# N-S FWHM ~120 deg = zenith +- 60 deg -> -10.7 deg < dec < 90 deg.
CHIME = DriftScanTelescope(
    name = 'CHIME',
    nu_min = 400 * u.MHz,
    nu_max = 800 * u.MHz,
    eta_A = 0.5,
    A_eff = 4 * 20 * 78 * u.m**2, # 4 of 20m x 78m cylinders
    T_sys = 50 * u.K,
    fwhm_ew = lambda nu: np.deg2rad(2.5) * (400 * u.MHz / nu).to(1).value,
    fwhm_ns = lambda nu: np.deg2rad(120),
    fixed_dec = True,
    dec_min = lambda nu: np.deg2rad(49.3 - 60), # site latitude - max zenith angle
    dec_max = lambda nu: np.deg2rad(90),
    l_max = 100 * u.m,
    dnu = lambda nu: 390 * u.kHz,
)

# CHORD: 512 x 6 m dishes.
CHORD = DriftScanTelescope(
    name = 'CHORD',
    nu_min = 300 * u.MHz,
    nu_max = 1500 * u.MHz,
    eta_A = 0.5,
    A_eff = 512 * np.pi * 3**2 * u.m**2,
    T_sys = 30 * u.K,
    fwhm_ew = lambda nu: 1.2 * (c.c / nu / (6 * u.m)).to(1).value,
    fwhm_ns = lambda nu: 1.2 * (c.c / nu / (6 * u.m)).to(1).value,
    fixed_dec = False,
    l_max = 150 * u.m,
)

# CHORD-zenith: CHORD pointed at the zenith (DRAO, latitude = 49.3 deg) throughout.
CHORD_ZENITH = replace(
    CHORD,
    name = 'CHORD-zenith',
    fixed_dec = True,
    dec_min = lambda nu: np.deg2rad(49.3) - CHORD.fwhm_ns(nu) / 2,
    dec_max = lambda nu: np.deg2rad(49.3) + CHORD.fwhm_ns(nu) / 2,
)
