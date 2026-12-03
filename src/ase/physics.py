import numpy as np
from astropy import units as u
from astropy import constants as c
from astropy.coordinates import SkyCoord, Galactic, GeocentricTrueEcliptic
from scipy import interpolate

from ase import DATA_DIR


#===== constants and physical values =====
m_pl = np.sqrt(c.hbar * c.c / c.G).to(u.g)
sigma_v = 116 * u.km/u.s

#--- dimensionless ---
sigma_v_over_c = (sigma_v / c.c).to(1).value
sigma_theta_d = (2 * sigma_v / c.c).to(1).value
ang_r_sun = (1 * u.R_sun / u.AU).to(1).value # [rad] angular radius of the Sun at 1 AU
Omega_sun = (np.pi*u.R_sun**2/u.AU**2).to(1).value
r_sun_AU = (1 * u.R_sun / u.AU).to(1).value # [AU] solar radius
x_s_sun_AU = 1 # [AU]


#===== axions =====
def nu_from_m_a(m_a):
    return (m_a / (4*np.pi) / c.hbar).to(u.MHz)

def m_a_from_nu(nu):
    return (4 * np.pi * c.hbar * nu).to(u.eV)

def nu_from_m_a_dimless(m_a):
    """nu [MHz] from m_a [eV]."""
    return (m_a * u.eV / (4*np.pi) / c.hbar).to(u.MHz).value

def m_a_from_nu_dimless(nu):
    """nu [MHz] from m_a [eV]."""
    return (4 * np.pi * c.hbar * nu * u.MHz).to(u.eV).value


#===== axion stars =====
def M_star_QCD(m_a):
    return 3.7e-13 * u.M_sun * (m_a / (1e-6 * u.eV))**(-1.1)

def M_star_ALP(m_a):
    return 2.2e-14 * u.M_sun * (m_a / (1e-6 * u.eV))**(-1.5)

def M_star(m_a, axion=None):
    if axion in ['QCD', 'QCD-string']:
        return M_star_QCD(m_a)
    elif axion == 'ALP':
        return M_star_ALP(m_a)
    else:
        raise ValueError("axion must be either 'QCD', 'QCD-string' or 'ALP'")

def R_star(m_a, axion=None):
    return (9.9 * m_pl**2 / (M_star(m_a, axion) * m_a**2) * c.hbar * c.c**3).to(u.R_sun)

_m_a_QCD, _f_star_QCD = np.loadtxt(DATA_DIR / "ma-fstar-QCD.txt", unpack=True)
_f_star_QCD_interp = interpolate.interp1d(np.log(_m_a_QCD), np.log(_f_star_QCD), kind="linear", bounds_error=True)

def f_star(m_a, axion=None):
    if axion == 'QCD':
        return np.exp(_f_star_QCD_interp(np.log(m_a.to(u.eV).value)))
    elif axion == 'QCD-string':
        return 0.1
    elif axion == 'ALP':
        return 0.4
    else:
        raise ValueError("axion must be either 'QCD', 'QCD-string' or 'ALP'")

m_a_QCD_min = np.min(_m_a_QCD) * u.eV
m_a_QCD_max = np.max(_m_a_QCD) * u.eV
m_a_QCD_string_min = 1e-22 * u.eV
m_a_QCD_string_max = 1e0 * u.eV
m_a_ALP_min = 1e-22 * u.eV
m_a_ALP_max = 1e0 * u.eV

def m_a_min_max(axion=None):
    if axion == 'QCD':
        return m_a_QCD_min, m_a_QCD_max
    elif axion == 'QCD-string':
        return m_a_QCD_string_min, m_a_QCD_string_max
    elif axion == 'ALP':
        return m_a_ALP_min, m_a_ALP_max
    else:
        raise ValueError("axion must be either 'QCD', 'QCD-string' or 'ALP'")


#===== solar echo =====
# Ecliptic coordinates:
# EX: Sun to Earth at autumnal equinox
# EY: Sun to Earth at winter solstice
# EZ: Ecliptic north pole (Earth orbit ~ right hand rule)

v_earth = 29.8 * u.km/u.s
rot_omega_earth = 2 * np.pi / (86164.1 * u.s) # sidereal rotation rate
celestial_north = np.array([0, np.sin(np.deg2rad(23.439)), np.cos(np.deg2rad(23.439))]) # ecliptic frame
v_bulk_mag = 220 * u.km/u.s
v_bulk_mag_over_c = (v_bulk_mag / c.c).to(1).value

def get_vhat_bulk():
    dm_vhat = SkyCoord(l=270*u.deg, b=0*u.deg, frame=Galactic) # Sun orbits clockwise, so DM moves counter-clockwise
    ecl_vhat = dm_vhat.transform_to(GeocentricTrueEcliptic)
    lon, lat = ecl_vhat.lon.rad, ecl_vhat.lat.rad
    return np.array([np.cos(lon)*np.cos(lat), np.sin(lon)*np.cos(lat), np.sin(lat)])

vhat_bulk = get_vhat_bulk()


#===== reference values =====
g_agg_ref = 1e-12 * u.GeV**-1
m_a_ref = 1e-6 * u.eV
n_star_ref = 1e-5 * u.AU**-3 # close to m_a_ref value for ALP/QCD axion stars

f_ASDM_ref = 0.4
rho_DM_ref = 0.46 * u.GeV/u.cm**3 / c.c**2

def n_star(m_a, axion=None, f_star_func=f_star, rho_DM=rho_DM_ref):
    return (f_star_func(m_a, axion) * rho_DM / M_star(m_a, axion)).to(u.AU**-3)


#===== Poisson statistics =====
def p_from_N(N):
    """In a Poisson process, the probability of 1 or more events
    occurring given the expected number of events N, P(n>=1|N)."""
    return 1 - np.exp(-N)

def N_from_p(p):
    """In a Poisson process, the expected number of events N given the
    probability of 1 or more events occurring P(n>=1|N)."""
    return - np.log(1 - p)
