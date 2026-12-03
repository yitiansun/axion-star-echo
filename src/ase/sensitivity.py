import numpy as np
from astropy import units as u
from astropy import constants as c
from scipy import interpolate

from ase import physics as phys
from ase.telescope import DriftScanTelescope

P_S = np.array([1e-3, 1e-2, 1e-1, 0.63212, 0.95])
AXIONS = ('QCD', 'QCD-string', 'ALP')
T_OBS_SUN = c.R_sun / phys.v_earth # typical echo transit, for pointing


#===== flux and S/N =====

def flux_echo(g_agg, m_a, x, src, axion=None):
    """Echo flux of a point-like star, S_e = (g^2 / 16) I_bar M_star / x^2."""
    I_bar = src.I_bar(phys.nu_from_m_a(m_a))
    return (c.hbar * c.c**4 * g_agg**2 / 16 * I_bar * phys.M_star(m_a, axion) / x**2
            ).to(u.Jy * u.kHz)

def max_image_size(m_a, src, tel):
    """Largest echo image [rad] that is both illuminated and in the primary beam.
    For a drift scan, the E-W FWHM is the narrower side of the beam."""
    nu = phys.nu_from_m_a(m_a)
    beam = tel.fwhm_ew(nu) if isinstance(tel, DriftScanTelescope) else tel.fov(nu)
    return np.minimum(src.theta_s, beam)

def x_best(m_a, src, tel, axion=None):
    """Distance below which the star overfills the image and g_agg stops improving."""
    return 2 * phys.R_star(m_a, axion=axion).to(u.AU) / max_image_size(m_a, src, tel)

def flux_ratio(m_a, x, src, tel, axion=None):
    """Actual flux over the point-source flux, times the 1/sqrt(N_pix) resolution penalty."""
    star_size = (2 * phys.R_star(m_a, axion=axion) / x).to(1).value # [rad]
    image_size = np.minimum(star_size, max_image_size(m_a, src, tel))
    sqrt_npix = np.maximum(1, image_size / tel.formed_beam_width(phys.nu_from_m_a(m_a)))
    return (image_size / star_size)**2 / sqrt_npix

def gagg_limit(m_a, x, src, tel, t_obs, axion=None):
    """g_agg [1/GeV] reaching S/N = 1 at distance x (array ok), since the echo goes as g^2.
    The echo line is narrower than the channel tel.dnu, so S/N ~ dnu^-1/2."""
    nu = phys.nu_from_m_a(m_a)
    dnu = tel.dnu(nu)
    signal = flux_echo(phys.g_agg_ref, m_a, x, src, axion=axion) / dnu
    noise = 2 * c.k_B / (tel.sens(nu) * np.sqrt(2 * dnu * t_obs))
    snr = (flux_ratio(m_a, x, src, tel, axion=axion) * signal / noise).to(1).value
    return (phys.g_agg_ref / np.sqrt(snr)).to(u.GeV**-1).value


#===== scans =====

def _loglinear_extend(N, g, N_max, n_from_end=10, r_threshold=0.9):
    """Append a point at N_max, extrapolating log g vs log N over the last n_from_end
    points, if that tail is log-linear (|corr| > r_threshold); else return as is."""
    log_N, log_g = np.log(N[-n_from_end:]), np.log(g[-n_from_end:])
    if np.abs(np.corrcoef(log_N, log_g)[0, 1]) < r_threshold:
        return N, g
    slope, intercept = np.polyfit(log_N, log_g, 1)
    return np.append(N, N_max), np.append(g, np.exp(intercept + slope * np.log(N_max)))


def scan_gagg_limit(x, N, t_obs, src, tel, nu_s, p_s=P_S, axions=AXIONS):
    """g_agg [1/GeV] reaching S/N = 1 at the nearest observable star, at probability p.

    The nearest star lies within x with probability p = 1 - exp(-N(x)), so g is
    interpolated against N on the x grid.

    Args:
        x     (Quantity (n_x,)): Earth-star distance grid
        N     (callable (i_nu, m_a, axion) -> (n_x,)): expected number of observable stars within x
        t_obs (callable (x, m_a, axion) -> Quantity): integration time

    Returns:
        {axion: (len(p_s), len(nu_s)) array, 'p_s', 'nu_s'}, NaN outside the axion's mass range
    """
    n_target = phys.N_from_p(p_s)
    limits = {'p_s': p_s, 'nu_s': nu_s}
    for axion in axions:
        m_a_min, m_a_max = phys.m_a_min_max(axion=axion)
        g = np.full((len(p_s), len(nu_s)), np.nan)
        for i, nu in enumerate(nu_s):
            m_a = phys.m_a_from_nu(nu)
            if not (m_a_min <= m_a <= m_a_max):
                continue
            # g(x) bottoms out at x_best, so a closer star never helps
            x_eff = np.maximum(x, x_best(m_a, src, tel, axion=axion))
            g_x = gagg_limit(m_a, x_eff, src, tel, t_obs(x_eff, m_a, axion), axion=axion)
            N_x = N(i, m_a, axion)
            if N_x[-1] < n_target.max():
                N_x, g_x = _loglinear_extend(N_x, g_x, n_target.max())
            g[:, i] = interpolate.interp1d(N_x, g_x, bounds_error=False, fill_value=np.nan)(n_target)
        limits[axion] = g
    return limits


def scan_gagg_limit_ref(x, n_ref, t_obs, src, tel, nu_s, **kwargs):
    """scan_gagg_limit with N rescaled from n_ref (n_x, n_nu), computed at physics.n_star_ref."""
    def N(i, m_a, axion):
        return (phys.n_star(m_a, axion=axion) / phys.n_star_ref).to(1).value * n_ref[:, i]
    return scan_gagg_limit(x, N, t_obs, src, tel, nu_s, **kwargs)


def scan_gagg_limit_distant(src, tel, nu_s, T=10 * u.yr, eps=0.5, **kwargs):
    """scan_gagg_limit for a distant source over a campaign of length T, observing a
    fraction eps (night) of each encounter."""
    x = np.geomspace(1e-2, 1e6, 4000) * u.AU
    def N(i, m_a, axion):
        return np.cumsum((src.dndx(x, m_a, axion=axion, T=T) * np.gradient(x)).to(1).value)
    def t_obs(x, m_a, axion):
        return eps * src.t_cross(x, m_a, axion=axion)
    return scan_gagg_limit(x, N, t_obs, src, tel, nu_s, **kwargs)


def scan_gagg_best(nu_s, src, tels, x, n_ref):
    """Best case: a star at x_best. Returns g for each telescope, the probability p of
    a star within x_best over the campaign, and x_best, keyed (axion, ...).

    Args:
        x     (Quantity (n_x,)): Earth-star distance grid of n_ref
        n_ref (array (n_x, n_nu)): campaign N(x) at physics.n_star_ref
    p is NaN where x_best lies below the grid (x_best < x[0])."""
    m_a_s = phys.m_a_from_nu(nu_s)
    limits = {'nu_s': nu_s}
    for axion in ['QCD', 'ALP']:
        m_a_min, m_a_max = phys.m_a_min_max(axion=axion)
        x_b = np.array([x_best(m_a, src, tels[0], axion=axion).value for m_a in m_a_s]) * u.AU
        for tel in tels:
            limits[(axion, tel.name)] = np.array([
                gagg_limit(m_a, x, src, tel, T_OBS_SUN, axion=axion) for m_a, x in zip(m_a_s, x_b)])
        def p(i, m_a, axion):
            if not (x[0] <= x_b[i] <= x[-1]):
                return np.nan
            N = (phys.n_star(m_a, axion=axion) / phys.n_star_ref).to(1).value * np.interp(x_b[i], x, n_ref[:, i])
            return phys.p_from_N(N)
        limits[(axion, 'p')] = np.array([p(i, m_a, axion) if m_a_min <= m_a <= m_a_max else np.nan
                                         for i, m_a in enumerate(m_a_s)])
        if axion == 'QCD':
            limits[('QCD-string', 'p')] = np.array([p(i, m_a, 'QCD-string') for i, m_a in enumerate(m_a_s)])
        limits[(axion, 'x_d_best')] = x_b.value
    return limits
