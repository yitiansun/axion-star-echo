import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from dataclasses import dataclass, field
from functools import lru_cache, partial

from astropy import units as u
from tqdm import tqdm

from ase import physics as phys
from ase.utils import load_npy, save_npy


EPSILON = 1e-9
HALF_PI_SAFE = 0.5 * np.pi - EPSILON  # tan() cutoff for the angular quadrature window
QUAD_N_SIGMA = 8.0  # half width of the v-space quadrature window, in sigma_v


#===== quadrature =====

@lru_cache(maxsize=None)
def _gauss_hermite(n):
    """Gauss-Hermite nodes/weights for the exp(-u**2) weight."""
    return np.polynomial.hermite.hermgauss(n)


@lru_cache(maxsize=None)
def _gauss_legendre(n):
    """Gauss-Legendre nodes/weights on [-1, 1]."""
    return np.polynomial.legendre.leggauss(n)


#===== drift scan =====

def night_frame(phi):
    """Frame of observation at one night at phase phi, in matrix form.
    NX: Sun to Earth (i.e. solar antipode)
    NY: Completes right-handed frame (east at the solar antipode)
    NZ: Celestial north with NX projected out

    Args:
        phi (scalar [rad]): night phase, 0 at autumnal equinox
    Returns:
        (3, 3) array: [NX, NY, NZ] in ecliptic coordinates
    """
    NX = np.array([np.cos(phi), np.sin(phi), 0.0])
    NZ = phys.celestial_north - (phys.celestial_north @ NX) * NX
    NZ /= np.linalg.norm(NZ)
    NY = np.cross(NZ, NX)
    return np.array([NX, NY, NZ])


def antipode_dec(phi):
    """Declination [rad] of the solar antipode at phase phi [rad]."""
    NX = np.array([np.cos(phi), np.sin(phi), 0.0])
    return np.arcsin(phys.celestial_north @ NX)


def gaussian_v_integral_rect(v0, sigma_v, x_perp, y_lo, y_hi, z_lo, z_hi, n_x=16, n_yz=32):
    """As gaussian_v_integral, for a rectangular FOV ang_y in [y_lo, y_hi],
    ang_z in [z_lo, z_hi], counting the full image disk Omega' whenever its
    center is inside.

    Same Gauss-Hermite in v_x, but the Gauss-Legendre nodes are placed in the
    image angles (a, b) = (ang_y, ang_z) rather than in (v_y, v_z), through the
    same v_perp = -scale * tan(ang). For a wide FOV the v window is no longer
    narrow, and Omega' ~ 1/|d|^2 peaks in v_perp with width ~ |d_x| near the
    caustic; in angles the Jacobian cancels it,
        x_perp^2 Omega' dv_y dv_z
            = x_perp^2 pi phys.r_sun_AU^2 / (4 x_ss^2) sec^2 a sec^2 b / (1 + tan^2 a + tan^2 b) da db,
    which is smooth and bounded. The angle window is intersected with the
    +-8 sigma_v Gaussian window mapped to angles.

    What remains singular is the caustic d_x = 0 (the image on the Earth), where
    the (v_y, v_z) integral has a kink, or a log divergence for a wide FOV. So
    v_x uses Gauss-Legendre on either side of it within +-8 sigma_v, with nodes
    clustered toward it by v = v_c -+ (v_c - edge) u^2.

    Args:
        v0 ((3,) array [1]): v_bulk gaussian mean
        sigma_v (scalar [1]): v_bulk gaussian width
        x_perp (scalar [AU]): perpendicular distance from the star to the line of sight
        y_lo, y_hi, z_lo, z_hi (scalar [rad]): FOV edges
        n_x, n_yz (int): number of quadrature nodes

    Returns:
        (scalar [AU^2]) velocity integrated position space area
    """
    v0 = jnp.asarray(v0)

    xl, wl = _gauss_legendre(n_yz)
    u, wu = _gauss_legendre(n_x)
    u, wu = 0.5 * (u + 1), 0.5 * wu  # on [0, 1]

    # v_x: Gauss-Legendre on either side of the caustic d_x = 0
    x_sun_star = x_perp + phys.x_s_sun_AU
    vx_lo, vx_hi = v0[0] - QUAD_N_SIGMA * sigma_v, v0[0] + QUAD_N_SIGMA * sigma_v
    v_c = jnp.clip(phys.x_s_sun_AU / (2.0 * x_sun_star), vx_lo, vx_hi)
    v_x = jnp.concatenate([v_c - (v_c - vx_lo) * u**2, v_c + (vx_hi - v_c) * u**2])  # (2 n_x,)
    w_x = jnp.concatenate([2 * (v_c - vx_lo) * u * wu, 2 * (vx_hi - v_c) * u * wu]) \
        * jnp.exp(-(v_x - v0[0]) ** 2 / (2.0 * sigma_v ** 2)) / (jnp.sqrt(2.0 * jnp.pi) * sigma_v)
    scale = (phys.x_s_sun_AU - 2.0 * x_sun_star * v_x) / (2.0 * x_sun_star) # dv / d(tan ang), signed

    def ang_window(lo, hi, v0_i):
        # ang = -arctan(v / scale), so the Gaussian window maps to an angle window
        g_lo = -jnp.arctan((v0_i - QUAD_N_SIGMA * sigma_v) / scale)
        g_hi = -jnp.arctan((v0_i + QUAD_N_SIGMA * sigma_v) / scale)
        a_lo = jnp.maximum(jnp.clip(lo, -HALF_PI_SAFE, HALF_PI_SAFE), jnp.minimum(g_lo, g_hi))
        a_hi = jnp.maximum(jnp.minimum(jnp.clip(hi, -HALF_PI_SAFE, HALF_PI_SAFE), jnp.maximum(g_lo, g_hi)), a_lo)
        return 0.5 * (a_lo + a_hi), 0.5 * (a_hi - a_lo)

    a_c, rho_a = ang_window(y_lo, y_hi, v0[1])
    b_c, rho_b = ang_window(z_lo, z_hi, v0[2])
    ta = jnp.tan(a_c[:, None] + rho_a[:, None] * xl[None, :])[:, :, None] # (n_x, n_yz, 1)
    tb = jnp.tan(b_c[:, None] + rho_b[:, None] * xl[None, :])[:, None, :] # (n_x, 1, n_yz)

    s = scale[:, None, None]
    g_yz = jnp.exp(-((-s * ta - v0[1]) ** 2 + (-s * tb - v0[2]) ** 2) / (2.0 * sigma_v ** 2)) \
        / (2.0 * jnp.pi * sigma_v ** 2)
    K = (1 + ta ** 2) * (1 + tb ** 2) / (1 + ta ** 2 + tb ** 2)

    wl2 = wl[:, None] * wl[None, :]
    yz = jnp.sum(g_yz * K * wl2[None, :, :], axis=(1, 2)) * rho_a * rho_b  # (2 n_x,)
    prefactor = x_perp ** 2 * jnp.pi * phys.r_sun_AU ** 2 / (4.0 * x_sun_star ** 2)
    return prefactor * jnp.sum(w_x * yz)


@dataclass(eq=False)
class DriftScanPhaseSpace:
    """
    Args:
        tel      (DriftScanTelescope): sets the declination window
        nu_s     (array of Quantity)
        xds_min  (float, [AU])
        xds_max  (float, [AU])
        n_xds    (int)
        n_night  (int): nights (Earth phases) sampled per year
        n_year   (int): years of observation
        avintg_kwargs (dict): keyword arguments for integration
    """
    tel: object
    nu_s: u.Quantity
    xds_min: float = 1 # [AU]
    xds_max: float = 1e6 # [AU]
    n_xds: int = 400
    n_night: int = 365
    n_year: int = 10
    avintg_kwargs: dict = field(default_factory=lambda: dict(n_x=16, n_yz=32))

    def __post_init__(self):
        self.xds_edges = np.geomspace(self.xds_min, self.xds_max, self.n_xds) # [AU]
        self.xds_s = 0.5 * (self.xds_edges[1:] + self.xds_edges[:-1]) # [AU]
        self.xd_s = self.xds_s - 1 # [AU]
        self.dx_s = np.diff(self.xds_edges) # [AU]

    def _z_windows(self, dec_a):
        """ang_z windows (n_nu, 2): a fixed dec band, or an antisolar-centered band, per nu.
        A fixed band is capped at ang_z = pi/2, the edge of the hemisphere around the antipode."""
        if self.tel.fixed_dec:
            n_nu = len(self.nu_s)
            z_lo = np.broadcast_to(self.tel.dec_min(self.nu_s) - dec_a, (n_nu,))
            z_hi = np.broadcast_to(np.minimum(self.tel.dec_max(self.nu_s) - dec_a, np.pi / 2), (n_nu,))
            return np.stack([z_lo, z_hi], axis=-1)
        w = self.tel.fwhm_ns(self.nu_s)
        return np.stack([-w / 2, w / 2], axis=-1)

    def evaluate(self):
        """Sets dndx_ref (x, nu) [1/AU] at n_star_ref, summed over nights and years."""
        def area_v(v0, x_perp, z_lo, z_hi):
            return gaussian_v_integral_rect(v0, phys.sigma_v_over_c, x_perp, -np.pi / 2, np.pi / 2,
                                            z_lo, z_hi, **self.avintg_kwargs)
        intg = jax.jit(jax.vmap(jax.vmap(area_v, in_axes=(None, 0, None, None)), in_axes=(None, None, 0, 0)))

        area = 0
        for phi in tqdm(np.linspace(0, 2 * np.pi, self.n_night, endpoint=False), desc=self.tel.name):
            v0 = night_frame(phi) @ (phys.v_bulk_mag_over_c * phys.vhat_bulk)
            z = self._z_windows(antipode_dec(phi))
            area = area + intg(v0, jnp.asarray(self.xd_s), z[:, 0], z[:, 1]).T # (x, n_w) [AU^2]

        dndx = phys.n_star_ref.to(u.AU**-3).value * np.asarray(area) * self.n_year
        self.dndx_ref = np.broadcast_to(dndx, (len(self.xd_s), len(self.nu_s))).copy()

    @property
    def n_ref(self):
        """Cumulative N(x) at n_star_ref, shape (x, nu)."""
        return np.cumsum(self.dndx_ref * self.dx_s[:, None], axis=0)

    #===== save and load =====

    def config(self):
        return {
            'nu_s': self.nu_s,
            'xds_min': self.xds_min,
            'xds_max': self.xds_max,
            'n_xds': self.n_xds,
            'n_night': self.n_night,
            'n_year': self.n_year,
            'avintg_kwargs': self.avintg_kwargs
        }

    def save(self, filename):
        save_npy(filename, {'config': self.config(), 'dndx_ref': self.dndx_ref})

    @classmethod
    def from_file(cls, filename, tel):
        data = load_npy(filename)
        obj = cls(tel, **data['config'])
        obj.dndx_ref = data['dndx_ref']
        return obj


#===== pointing =====

def _safe_arccos(x):
    """arccos with finite gradients at |x| >= 1 (the boundary is given zero grad)."""
    xc = jnp.clip(x, -1.0, 1.0)
    interior = jnp.abs(xc) < 1.0
    x_grad_safe = jnp.where(interior, xc, 0.0)            # branch evaluated with finite slope
    boundary = jnp.where(xc > 0.0, 0.0, jnp.pi)            # arccos(+-1), constant grad
    return jnp.where(interior, jnp.arccos(x_grad_safe), boundary)


def circle_intersection_area(d, r1, r2):
    """Area of intersection of two circles with radii r1, r2 and center distance d."""

    d_safe = jnp.where(d == 0, EPSILON, d)

    x1 = (d_safe**2 + r1**2 - r2**2) / (2 * d_safe * r1)
    x2 = (d_safe**2 + r2**2 - r1**2) / (2 * d_safe * r2)
    a1 = r1**2 * _safe_arccos(x1)
    a2 = r2**2 * _safe_arccos(x2)

    # Heron term; mask the non-overlap region (prod <= 0) with a grad-safe sqrt
    prod = (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)
    prod_pos = prod > 0.0
    a3 = jnp.where(prod_pos, 0.5 * jnp.sqrt(jnp.where(prod_pos, prod, 1.0)), 0.0)

    partial_overlap = a1 + a2 - a3
    nested = jnp.pi * jnp.minimum(r1, r2) ** 2

    no_overlap = d >= (r1 + r2)
    is_nested = d <= jnp.abs(r1 - r2)

    return jnp.where(no_overlap, 0.0, jnp.where(is_nested, nested, partial_overlap))


def image_y_z_r(v, x_perp):
    """Angular y, z position and angular radius of the shifted image of the Sun.

    d_sun fixes the *line* through the Earth and the shifted image, not a ray:
    the axion star may sit at either end of it. When the image is displaced past
    the Earth along the line of sight (d_sun[0] < 0, i.e. |2 x_ss v_x| > 1 AU,
    which happens for a large fraction of the velocity distribution once
    x_ss >~ 1350 AU) the two ends differ by pi, and arctan2 returns the one near
    +-pi -- placing the star ~180 deg from antipodal, where no beam pointed near
    the antipodal direction can see it. The echo still arrives from the star's
    direction, which is on the antipodal side, so take the branch nearer
    ang = 0. Flipping d_sun does exactly that and leaves d_mag untouched.
    """

    x_sun_star = x_perp + phys.x_s_sun_AU # approximately true
    d_sun = jnp.array([phys.x_s_sun_AU, 0.0, 0.0]) + 2 * x_sun_star * v

    d_mag = jnp.sqrt(d_sun[0] ** 2 + d_sun[1] ** 2 + d_sun[2] ** 2)

    d_sun = jnp.where(d_sun[0] < 0, -d_sun, d_sun) # branch nearest antipodal

    ang_y = -jnp.arctan2(d_sun[1], d_sun[0])
    ang_z = -jnp.arctan2(d_sun[2], d_sun[0])
    ang_r = phys.r_sun_AU / d_mag

    return ang_y, ang_z, ang_r


def position_space_solid_angle(v, x_perp, pointing_y, pointing_r):
    """Position space available solid angle given v, x_perp, and pointing."""

    ang_y, ang_z, ang_r = image_y_z_r(v, x_perp)
    ang_delta = jnp.sqrt((ang_y - pointing_y)**2 + ang_z**2)
    return circle_intersection_area(ang_delta, ang_r, pointing_r)

@partial(jax.vmap, in_axes=(0, None, None, None))
def position_space_factor(v, x_perp, pointing_y, pointing_r):
    """Integrand for position space solid angle integral."""

    return x_perp ** 2 * position_space_solid_angle(v, x_perp, pointing_y, pointing_r)


#--- v integral ---

def gaussian_v_integral(v0, sigma_v, x_perp, pointing_y, pointing_r, n_x=16, n_yz=32):
    """Integral of position_space_factor over v against an isotropic Gaussian.

    Computes  J = \\int d^3v  N(v; v0, sigma_v**2 I)  position_space_factor(v, ...)
    at fixed x_perp.

    The integrand is nonzero only where the Sun's image disk overlaps the
    pointing disk, i.e. where  ang_delta < ang_r + pointing_r.  For each v_x this
    confines (v_y, v_z) to a small region, so we use:
      - Gauss-Hermite in v_x, matched to the Gaussian via v_x = v0_x + sqrt(2) sigma_v u;
      - Gauss-Legendre in v_y, v_z over a box bracketing that region, mapped from
        the angular overlap condition at each v_x node through the exact
        v_perp = -scale * tan(ang).  The box must use tan(ang), not ang: see the
        comment at the window construction below.
    Outside the overlap region the integrand vanishes exactly, so the box costs
    no accuracy; it is further intersected with a +-8 sigma_v Gaussian window,
    which truncates at the 1e-15 level.

    n_x, n_yz set the number of quadrature nodes per dimension. The defaults
    reach ~1e-6 relative accuracy: v_x is smooth (few Gauss-Hermite nodes
    suffice), while v_y, v_z need more nodes because the lens area has a
    (gap)**1.5 edge at the overlap boundary. Cost scales as n_x * n_yz**2, so
    raise n_yz first if more accuracy is needed.

    Args:
        v0 ((3,) array [1]): v_bulk gaussian mean
        sigma_v (scalar [1]): v_bulk gaussian width
        x_perp (scalar [AU]): perpendicular distance from the star to the line of sight
        pointing_y (scalar [rad]): pointing y angle
        pointing_r (scalar [rad]): pointing angular radius
        n_x, n_yz (int): number of quadrature nodes

    Returns:
        (scalar [AU^2]) velocity integrated position space area
    """
    v0 = jnp.asarray(v0)

    xh, wh = _gauss_hermite(n_x)       # weight exp(-u**2)
    xl, wl = _gauss_legendre(n_yz)     # on [-1, 1]

    # --- v_x: Gauss-Hermite (carries the v_x Gaussian) ---
    v_x = v0[0] + jnp.sqrt(2.0) * sigma_v * xh                      # (n_x,)

    # geometry setting the (v_y, v_z) overlap support, per v_x node.
    # image_y_z_r measures the angles with arctan2, so the exact map is
    # ang = -arctan(2 x_ss v_perp / d_x), i.e. v_perp = -scale * tan(ang), and
    # the beam accepts ang_y in [pointing_y - R, pointing_y + R], |ang_z| <= R.
    # Linearising this (tan(ang) -> ang) displaces the window by
    # tan(pointing_y) - pointing_y, which is 6.2e-3 rad at 15 deg and 5.4e-2 rad
    # at 30 deg. Once that exceeds R ~ pointing_r the nodes land entirely off the
    # support and the integral collapses towards zero, silently and without any
    # convergence warning. Only the magnitudes need |d_x|: with signed d_x,
    # R = phys.r_sun_AU/d_x + pointing_r goes negative and the window collapses to zero
    # at d_x = -phys.r_sun_AU/pointing_r, starving the quadrature of exactly the phase
    # space the branch fix in image_y_z_r recovers.
    x_sun_star = x_perp + phys.x_s_sun_AU
    d_x = phys.x_s_sun_AU + 2.0 * x_sun_star * v_x                        # (n_x,)
    abs_d_x = jnp.abs(d_x)
    ang_r = phys.r_sun_AU / abs_d_x                                    # ~image angular radius
    R = ang_r + pointing_r                                        # overlap cutoff radius
    scale = d_x / (2.0 * x_sun_star)                              # dv / d(tan ang), signed

    # exact angular window -> v window. tan is clipped just inside +-pi/2: ang
    # never leaves that range (image_y_z_r flips to d_x > 0 first), but ang_r
    # diverges as |d_x| -> 0 and would otherwise send R through the tan pole.
    edge_lo = -scale * jnp.tan(jnp.clip(pointing_y - R, -HALF_PI_SAFE, HALF_PI_SAFE))
    edge_hi = -scale * jnp.tan(jnp.clip(pointing_y + R, -HALF_PI_SAFE, HALF_PI_SAFE))
    vy_lo = jnp.minimum(edge_lo, edge_hi)
    vy_hi = jnp.maximum(edge_lo, edge_hi)
    vz_hi = jnp.abs(scale) * jnp.tan(jnp.clip(R, 0.0, HALF_PI_SAFE))
    vz_lo = -vz_hi

    # intersect with the support of the Gaussian. Near the |d_x| -> 0 caustic the
    # angular window opens up to the whole sky and the v window runs away; the
    # Gaussian is what actually bounds the integral there.
    vy_lo = jnp.maximum(vy_lo, v0[1] - QUAD_N_SIGMA * sigma_v)
    vy_hi = jnp.maximum(jnp.minimum(vy_hi, v0[1] + QUAD_N_SIGMA * sigma_v), vy_lo)
    vz_lo = jnp.maximum(vz_lo, v0[2] - QUAD_N_SIGMA * sigma_v)
    vz_hi = jnp.maximum(jnp.minimum(vz_hi, v0[2] + QUAD_N_SIGMA * sigma_v), vz_lo)

    v_y_center, rho_y = 0.5 * (vy_lo + vy_hi), 0.5 * (vy_hi - vy_lo)
    v_z_center, rho_z = 0.5 * (vz_lo + vz_hi), 0.5 * (vz_hi - vz_lo)

    # --- v_y, v_z: Gauss-Legendre over [center - rho, center + rho] per v_x node ---
    v_y = v_y_center[:, None] + rho_y[:, None] * xl[None, :]      # (n_x, n_yz)
    v_z = v_z_center[:, None] + rho_z[:, None] * xl[None, :]      # (n_x, n_yz)

    shape = (n_x, n_yz, n_yz)
    VX = jnp.broadcast_to(v_x[:, None, None], shape)
    VY = jnp.broadcast_to(v_y[:, :, None], shape)
    VZ = jnp.broadcast_to(v_z[:, None, :], shape)

    V = jnp.stack([VX, VY, VZ], axis=-1).reshape(-1, 3)
    F = position_space_factor(V, x_perp, pointing_y, pointing_r).reshape(shape)

    # transverse Gaussian weight (v_x part already in the Gauss-Hermite weights)
    g_yz = jnp.exp(-((VY - v0[1]) ** 2 + (VZ - v0[2]) ** 2) / (2.0 * sigma_v ** 2)) \
        / (2.0 * jnp.pi * sigma_v ** 2)

    # integrate v_y, v_z: \int dv_y dv_z = rho_y rho_z * sum_jk wl_j wl_k (.)
    wl2 = wl[:, None] * wl[None, :]                               # (n_yz, n_yz)
    yz = jnp.sum(g_yz * F * wl2[None, :, :], axis=(1, 2)) * rho_y * rho_z  # (n_x,)

    # integrate v_x: \int dv_x N_x(v_x) (.) = (1/sqrt(pi)) sum_i wh_i (.)
    return jnp.sum(wh * yz) / jnp.sqrt(jnp.pi)


#--- v_bulk and earth geometry ---

def phi_rot_matrix(phi):
    return jnp.array([
        [jnp.cos(phi), -jnp.sin(phi), 0],
        [jnp.sin(phi), jnp.cos(phi), 0],
        [0, 0, 1]
    ])

def rotate_to_xy_plane(v):
    """Rotate vector v around the x-axis so it lies in the x-y plane."""
    x, y, z = v
    t = -jnp.arctan2(z, y)  # angle to zero out z-component
    c, s = jnp.cos(t), jnp.sin(t)
    Rx = jnp.array([
        [1, 0,  0],
        [0, c, -s],
        [0, s,  c]
    ])
    return Rx @ v


#--- phase space integration ---

def _area_v_integral(v_bulk, xds, thetai, dthetai_max, **kwargs):
    """
    Compute the effective available shell area on x_d^2
    integral over v_bulk's distribution.

    Args:
        v_bulk        (vector, [1]): bulk velocity
        xds           (scalar, [AU]): distance to axion star from the sun
        thetai        (scalar, [rad]): angle of LOS from the sun-earth line
        dthetai_max   (scalar, [rad]): 1/2 size of FOV
    """
    return gaussian_v_integral(v_bulk, phys.sigma_v_over_c, xds - 1, thetai, dthetai_max, **kwargs)


@dataclass(eq=False)
class PointingPhaseSpace:
    """
    Args:
        tel      (PointingTelescope): sets the FOV (not saved; both SKAs share it)
        nu_s     (array of Quantity)
        xds_min  (float, [AU])
        xds_max  (float, [AU])
        n_xds    (int)
        thetai_s (array, [rad]): pointing offsets from the antisolar direction
        n_night  (int): nights (Earth phases) sampled per year
        n_year   (int): years of observation
        avintg_kwargs (dict): keyword arguments for integration
    """
    tel: object
    nu_s: u.Quantity
    xds_min: float = 1 # [AU]
    xds_max: float = 1e6 # [AU]
    n_xds: int = 1000
    thetai_s: np.ndarray = field(default_factory=lambda: np.array([0.])) # [rad]
    n_night: int = 365
    n_year: int = 10
    avintg_kwargs: dict = field(default_factory=lambda: dict(n_x=32, n_yz=64))

    def __post_init__(self):
        self.xds_edges = np.geomspace(self.xds_min, self.xds_max, self.n_xds) # [AU]
        self.xds_s = 0.5 * (self.xds_edges[1:] + self.xds_edges[:-1]) # [AU]
        self.xd_s = self.xds_s - 1 # [AU]
        self.dx_s = np.diff(self.xds_edges) # [AU]

        self.thetai_s = np.array(self.thetai_s) # [rad]
        self.phi_earth_s = np.linspace(0, 2 * np.pi, self.n_night, endpoint=False) # [rad]
        self.dthetai_max_s = jnp.asarray(self.tel.fov(self.nu_s) / 2) # [rad]
        self.dndx_ref = None
        self.n = None


    def v_bulk_from_phi(self, phi):
        v_bulk = phi_rot_matrix(phi) @ (phys.v_bulk_mag_over_c * phys.vhat_bulk) # v_bulk, but earth rotated to (-1, 0, 0)
        v_bulk = rotate_to_xy_plane(v_bulk) # rotate v_bulk so it lies in the x-y plane
        if jnp.abs(v_bulk[2]) < 1e-10:
            v_bulk = v_bulk.at[2].set(0) # ensure v_bulk has vanishing z-component
        return v_bulk

    def _config_integral(self, VMAP_DIM=3):
        _av_intg = partial(_area_v_integral, **self.avintg_kwargs)
        if VMAP_DIM == 3:
            self._area_intg_vmap = jax.jit(jax.vmap(_av_intg, in_axes=(None, 0, 0, 0)))
        elif VMAP_DIM == 2:
            self._area_intg_vmap = jax.jit(jax.vmap(_av_intg, in_axes=(None, 0, 0, None)))

    def _evaluate_with_v_bulk(self, v_bulk, VMAP_DIM=3):
        if VMAP_DIM == 3:
            x_grid, t_grid, d_grid = jnp.meshgrid(
                self.xds_s,
                self.thetai_s,
                self.dthetai_max_s,
                indexing='ij'
            )
            x_in, t_in, d_in = x_grid.ravel(), t_grid.ravel(), d_grid.ravel()
            area = self._area_intg_vmap(v_bulk, x_in, t_in, d_in).reshape(
                len(self.xds_s), len(self.thetai_s), len(self.dthetai_max_s)
            ) # [AU^2]
        elif VMAP_DIM == 2:
            area = np.zeros((len(self.xds_s), len(self.thetai_s), len(self.dthetai_max_s))) # [AU^2]
            for i_dthetai, dthetai_max in enumerate(self.dthetai_max_s):
                x_grid, t_grid = jnp.meshgrid(
                    self.xds_s,
                    self.thetai_s,
                    indexing='ij'
                )
                x_in, t_in = x_grid.ravel(), t_grid.ravel()
                area[:, :, i_dthetai] = self._area_intg_vmap(v_bulk, x_in, t_in, dthetai_max).reshape(
                    len(self.xds_s), len(self.thetai_s)
                ) # [AU^2]
        return (phys.n_star_ref).to(u.AU**-3).value * area


    def evaluate_single_v_bulk(self, v_bulk, VMAP_DIM=3):
        self._config_integral(VMAP_DIM=VMAP_DIM)
        self.dndx_ref = self._evaluate_with_v_bulk(v_bulk, VMAP_DIM=VMAP_DIM)
        self.evaluate_dists()


    def evaluate(self, VMAP_DIM=3):
        """Evaluate the phase space integral.

        Args:
            VMAP_DIM {2, 3}: vmap dimension.

        Returns:
            dndx_ref (array, [1/AU]): shape (x, thetai, dthetai/nu)
        """
        # dndx = area_v_intg(v_bulk, x_d, thetai, dthetai_max) * n_star_ref * n_year
        self.dndx_ref = np.zeros((len(self.xds_s), len(self.thetai_s), len(self.dthetai_max_s))) # [1/AU]
        self._config_integral(VMAP_DIM=VMAP_DIM)

        for i_phi, phi in enumerate(tqdm(self.phi_earth_s, desc='pointing')):
            v_bulk = self.v_bulk_from_phi(phi)
            dndx_single = self._evaluate_with_v_bulk(v_bulk, VMAP_DIM=VMAP_DIM)
            self.dndx_ref += dndx_single
        self.dndx_ref *= self.n_year
        self.evaluate_dists()

    def evaluate_dists(self, ratio=1):
        """ratio = n_star / n_star_ref"""
        if self.dndx_ref is None:
            raise ValueError("dndx_ref is not evaluated yet. Call evaluate() first.")
        self.dndx = self.dndx_ref * ratio # [1/AU]
        dn = self.dndx * self.dx_s[:, None, None] # [1]
        self.n = np.cumsum(dn, axis=0) # [1]
        self.pdf = self.dndx * np.exp(-self.n) # [1/AU]
        self.cdf = 1 - np.exp(-self.n) # [1]

    @property
    def n_ref(self):
        """Cumulative N(x) at phys.n_star_ref, shape (x, thetai, nu)."""
        return np.cumsum(self.dndx_ref * self.dx_s[:, None, None], axis=0)

    #===== save and load =====

    def config(self):
        return {
            'xds_min': self.xds_min,
            'xds_max': self.xds_max,
            'n_xds': self.n_xds,
            'thetai_s': self.thetai_s,
            'nu_s': self.nu_s,
            'n_night': self.n_night,
            'n_year': self.n_year,
            'avintg_kwargs': self.avintg_kwargs
        }

    def save(self, filename):
        data = {
            'config': self.config(),
            'dndx_ref': np.array(self.dndx_ref) if self.dndx_ref is not None else None
        }
        save_npy(filename, data)

    @classmethod
    def from_file(cls, filename, tel):
        data = load_npy(filename)
        obj = cls(tel, **data['config'])
        obj.dndx_ref = data['dndx_ref']
        return obj
