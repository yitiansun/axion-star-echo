import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.text as mtext
from matplotlib.path import Path
from matplotlib.animation import FuncAnimation

from ase import PLOTS_DIR, TMP_DIR


def main(frame=None):
    # --- scene ---
    extent  = (-3.5, 0.4, -0.5, 0.9)
    x_sun   = np.array([0, 0])
    x_sun_shifted = np.array([-0.2, 0.6])   # where the sun copy slides to
    x_AS    = np.array([-3, 0])       # axion star
    x_earth = np.array([-1, 0])
    r_sun   = 0.2
    r_AS    = r_sun * 1.2
    r_orbit = 1.0                     # big (Earth-orbit) circle
    v_AS_len_ini = 0.1
    v_AS_len_fin = 0.5
    x_src   = -0.15                   # where the forward rays start
    y_text  = -0.35
    fontsize = 10
    acolor  = 'C0'

    fig, ax = plt.subplots(figsize=(6, 6 * (extent[3] - extent[2]) / (extent[1] - extent[0])))
    fig.subplots_adjust(0, 0, 1, 1)

    # --- geometry ---
    T_up, T_dn = tangent_points(x_earth, x_AS, r_AS)       # AS tangent points
    src_up = point_at_x(x_earth, T_up, x_src)
    src_dn = point_at_x(x_earth, T_dn, x_src)
    v_AS_hat = (x_sun_shifted - x_sun) / np.linalg.norm(x_sun_shifted - x_sun)

    # --- actors ---
    earth        = Dot(ax, x_earth, color='k', ms=5, zorder=10)
    tangent_rays = Beam(ax, [(src_up, T_up), (src_dn, T_dn)], lw=0.5, color='gray', alpha=0.5)
    source_disk  = Fade(ax, patches.Ellipse((x_src, 0), 0.06, 0.2, fc='darkgray', ec='none', zorder=5))
    trapezoid    = Trapezoid(ax, x_AS, r_AS, x_sun, x_sun_shifted, r_sun, alpha=0.2, fc=acolor, ec='none', zorder=0)
    sun_copy     = Disk(ax, x_sun, x_sun_shifted, r_sun, edgecolor='k', facecolor='white', lw=1, zorder=2)
    shift_line   = Beam(ax, [(x_sun, x_sun_shifted)], lw=1, ls='--', color='gray', alpha=0.7, zorder=5)
    echo_beam    = FillBeam(ax, (T_up, T_dn), x_earth, fc=acolor, ec='none', alpha=0.6, zorder=0)
    echo_arc     = ArcOnCircle(ax, x_sun, r_orbit, x_AS, r_AS, x_sun, x_sun_shifted, r_sun,
                               alpha=0.5, edgecolor=acolor, lw=5)
    v_arrow      = Arrow(ax, x_AS, v_AS_hat, v_AS_len_ini, v_AS_len_fin, arrowstyle='-|>,head_length=0.7,head_width=0.18',
                         mutation_scale=10, alpha=1, color=acolor, zorder=3)
    text_axionecho  = Fade(ax, mtext.Text(-2, y_text, "Axion echoes", color=acolor, fontsize=fontsize, ha='center'))
    text_echoregion = Fade(ax, mtext.Text(-1, y_text, "Echo region", color=acolor, fontsize=fontsize, ha='center'))
    text_earth      = Fade(ax, mtext.Text(x_earth[0], y_text, "Earth", fontsize=fontsize, ha='center', va='center'), built=True)
    text_motion     = Fade(ax, mtext.Text(-3-r_AS, 0.6, "Considering axion star motion...", fontsize=fontsize, ha='left'))
    text_v          = Fade(ax, mtext.Text(-3.2, 0, r"$\vec v_\star$", fontsize=fontsize, color=acolor, ha='left'))
    text_shifted    = Fade(ax, mtext.Text(x_sun_shifted[0], x_sun_shifted[1] - r_sun - 0.03, "Shifted Sun image",
                           fontsize=fontsize, ha='center', va='top'))
    text_shifted_echo = Fade(ax, mtext.Text(-0.95, 0.08, "Shifted echo region", color=acolor, fontsize=fontsize, ha='center', va='center'))

    # --- choreography ---
    timeline = [
        stage(60, grow(tangent_rays), grow(source_disk)),
        stage(50, grow(echo_beam), grow(text_axionecho)),
        pause(30),
        stage(30, fade_in(trapezoid)),
        stage(30, fade_in(echo_arc),
            fade_out(earth), fade_out(text_earth), fade_out(tangent_rays), fade_out(echo_beam), fade_out(text_axionecho), fade_out(source_disk)),
        stage(30, grow(text_echoregion)),
        pause(90),
        # frame: 320
        stage(30, grow(text_motion), grow(text_v), fade_in(v_arrow)),
        pause(30),
        stage(60, grow(trapezoid), grow(sun_copy), grow(shift_line), grow(echo_arc), grow(v_arrow)),   # sun copy slides out; trapezoid, arc & arrow follow
        stage(30, grow(text_shifted), grow(text_shifted_echo), fade_out(text_echoregion)),
        pause(90),
    ]

    # --- static scene ---
    show_axes = False                 # axis borders and grid
    ax.add_patch(patches.Circle(x_sun, r_orbit, edgecolor='gray', facecolor='none', lw=1, ls='--'))
    ax.add_patch(patches.Circle(x_AS, r_AS, edgecolor='none', facecolor='k', alpha=0.2))
    ax.add_patch(patches.Circle(x_sun, r_sun, edgecolor='k', facecolor='white', lw=1))
    ax.text(x_sun[0], y_text, 'Sun', ha='center', va='center', fontsize=fontsize)
    ax.text(x_AS[0],  y_text, 'Axion star', ha='center', va='center', fontsize=fontsize)
    ax.set_xticks(np.arange(np.ceil(extent[0]), np.floor(extent[1]) + 1, 1))
    ax.set_yticks(np.arange(np.ceil(extent[2]), np.floor(extent[3]) + 1, 1))
    ax.grid(True, color='0.85', lw=0.8)
    ax.set(xlim=(extent[0], extent[1]), ylim=(extent[2], extent[3]), aspect='equal')
    ax.set(xticklabels=[], yticklabels=[])
    ax.axis('on' if show_axes else 'off')

    if frame is None:
        render(fig, timeline, 'animation.gif', fps=30)
    else:
        play(timeline, frame)
        fn = TMP_DIR / f"animation-frame{frame}.png"
        fn.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fn)
        print(f"wrote {fn}")


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def ease(p):
    return p * p * (3 - 2 * p)        # smoothstep: slow in, slow out

def lerp(a, b, p):
    return a + (b - a) * p


# --- geometry ---------------------------------------------------------------

def tangent_points(P, C, R):
    """Tangent points on circle (center C, radius R) seen from external point P."""
    P = np.asarray(P, float)
    C = np.asarray(C, float)
    d = np.linalg.norm(P - C)
    u = (P - C) / d                   # unit C -> P
    u_perp = np.array([-u[1], u[0]])  # 90 deg CCW
    cos_b = R / d
    sin_b = np.sqrt(1 - cos_b**2)
    T_up = C + R * (cos_b * u + sin_b * u_perp)   # upper side
    T_dn = C + R * (cos_b * u - sin_b * u_perp)   # lower side
    return T_up, T_dn

def point_at_x(P, T, x0):
    """Point on line P->T at x = x0."""
    P = np.asarray(P, float)
    T = np.asarray(T, float)
    t = (x0 - P[0]) / (T[0] - P[0])
    return P + t * (T - P)

def trapezoid_between(c1, r1, c2, r2):
    """Quadrilateral bridging circles (c1, r1) and (c2, r2) along the chords
    perpendicular to the line joining their centers, so it stays square to that
    line at any orientation (for c2 due-right of c1 these are the N/S poles)."""
    c1 = np.asarray(c1, float)
    c2 = np.asarray(c2, float)
    d = c2 - c1
    u_perp = np.array([-d[1], d[0]]) / np.linalg.norm(d)   # unit normal to c1 -> c2
    return np.array([
        c1 + r1 * u_perp,   # c1 side, +normal
        c2 + r2 * u_perp,   # c2 side, +normal
        c2 - r2 * u_perp,   # c2 side, -normal
        c1 - r1 * u_perp,   # c1 side, -normal
    ])

def arc_in_polygon(center, radius, poly, n=3600):
    """(theta1, theta2) deg of the arc of circle (center, radius) that lies inside `poly`.

    Samples the circle and keeps the points inside the polygon, so it works for any
    shape; assumes the inside points form a single arc (true here)."""
    th = np.linspace(0, 360, n, endpoint=False)
    center = np.asarray(center, float)
    pts = center + radius * np.column_stack([np.cos(np.radians(th)), np.sin(np.radians(th))])
    inside = Path(np.asarray(poly)).contains_points(pts)
    if not inside.any():
        raise ValueError("circle does not overlap the polygon")
    shift = int(np.argmin(inside))                          # rotate to start just outside
    th_r, inside_r = np.roll(th, -shift), np.roll(inside, -shift)
    on = np.where(inside_r)[0]
    return float(th_r[on[0]]), float(th_r[on[-1]])


# --- actors -----------------------------------------------------------------

class Beam:
    """Straight lines that grow start -> end (set_progress) and fade (set_alpha)."""

    def __init__(self, ax, segments, **style):
        self.segments = [(np.asarray(a, float), np.asarray(b, float)) for a, b in segments]
        self.lines = [ax.plot([], [], **style)[0] for _ in self.segments]

    def set_progress(self, p):
        for line, (start, end) in zip(self.lines, self.segments):
            if p <= 0:
                line.set_data([], [])              # not yet visible
            else:
                tip = lerp(start, end, p)
                line.set_data([start[0], tip[0]], [start[1], tip[1]])

    def set_alpha(self, a):
        for line in self.lines:
            line.set_alpha(float(np.clip(a, 0, 1)))


class FillBeam:
    """A filled beam with a fixed `base` edge whose top edge sweeps base -> `apex`
    (set_progress), collapsing to the apex point at p=1. Fades via set_alpha."""

    def __init__(self, ax, base, apex, alpha=1.0, **style):
        self.b0 = np.asarray(base[0], float)
        self.b1 = np.asarray(base[1], float)
        self.apex = np.asarray(apex, float)
        self.base_alpha = alpha
        self.patch = patches.Polygon([self.b0, self.b0, self.b1, self.b1],
                                     closed=True, alpha=alpha, **style)
        ax.add_patch(self.patch)

    def set_progress(self, p):
        top0 = lerp(self.b0, self.apex, p)
        top1 = lerp(self.b1, self.apex, p)
        self.patch.set_xy([self.b0, top0, top1, self.b1])

    def set_alpha(self, a):
        self.patch.set_alpha(self.base_alpha * float(np.clip(a, 0, 1)))


class Fade:
    """Any artist (patch or text) that fades in to `alpha` (set_progress)
    and can fade out (set_alpha). Pass built=True to start fully shown, for
    things that are visible from frame 0 and only ever fade out."""

    def __init__(self, ax, artist, alpha=1.0, built=False):
        self.artist, self.base = artist, alpha
        self._build, self._opacity = (1.0 if built else 0.0), 1.0
        ax.add_artist(artist)
        self._refresh()

    def _refresh(self):
        self.artist.set_alpha(self.base * self._build * self._opacity)

    def set_progress(self, p):
        self._build = float(np.clip(p, 0, 1)); self._refresh()

    def set_alpha(self, a):
        self._opacity = float(np.clip(a, 0, 1)); self._refresh()


class Dot:
    """A point marker, shown fully by default, that can fade (set_alpha)."""

    def __init__(self, ax, xy, **style):
        (self.line,) = ax.plot([xy[0]], [xy[1]], 'o', **style)

    def set_alpha(self, a):
        self.line.set_alpha(float(np.clip(a, 0, 1)))


class Disk:
    """A circle that slides c0 -> c1 (set_progress) and fades (set_alpha)."""

    def __init__(self, ax, c0, c1, r, **style):
        self.c0, self.c1 = np.asarray(c0, float), np.asarray(c1, float)
        self.patch = patches.Circle(self.c0, r, **style)
        ax.add_patch(self.patch)

    def set_progress(self, p):
        self.patch.set_center(lerp(self.c0, self.c1, float(np.clip(p, 0, 1))))

    def set_alpha(self, a):
        self.patch.set_alpha(float(np.clip(a, 0, 1)))


class Arrow:
    """An arrow from `start` along unit vector `hat`, whose length grows l0 -> l1
    (set_progress). Fades via set_alpha, starting hidden."""

    def __init__(self, ax, start, hat, l0, l1, alpha=1.0, **style):
        self.start, self.hat = np.asarray(start, float), np.asarray(hat, float)
        self.l0, self.l1, self.base = l0, l1, alpha
        self.patch = patches.FancyArrowPatch(self.start, self.start + l0 * self.hat,
                                             shrinkA=0, shrinkB=0, alpha=0, **style)
        ax.add_patch(self.patch)

    def set_progress(self, p):
        l = lerp(self.l0, self.l1, float(np.clip(p, 0, 1)))
        self.patch.set_positions(self.start, self.start + l * self.hat)

    def set_alpha(self, a):
        self.patch.set_alpha(self.base * float(np.clip(a, 0, 1)))


class Trapezoid:
    """Trapezoid bridging a fixed circle (`c_fix`, `r_fix`) to a circle of radius `r`
    whose center slides c0 -> c1 (set_progress), staying square to the line between
    the two centers. Fades via set_alpha."""

    def __init__(self, ax, c_fix, r_fix, c0, c1, r, alpha=1.0, **style):
        self.c_fix, self.r_fix = np.asarray(c_fix, float), r_fix
        self.c0, self.c1, self.r = np.asarray(c0, float), np.asarray(c1, float), r
        self.base, self._opacity = alpha, 1.0
        self.patch = patches.Polygon(trapezoid_between(self.c_fix, self.r_fix, self.c0, self.r),
                                     closed=True, alpha=0, **style)
        ax.add_patch(self.patch)

    def set_progress(self, p):
        c = lerp(self.c0, self.c1, float(np.clip(p, 0, 1)))
        self.patch.set_xy(trapezoid_between(self.c_fix, self.r_fix, c, self.r))

    def set_alpha(self, a):
        self._opacity = float(np.clip(a, 0, 1))
        self.patch.set_alpha(self.base * self._opacity)


class ArcOnCircle:
    """The arc of circle (`center`, `radius`) that lies inside a trapezoid bridging
    (`c_fix`, `r_fix`) to a circle of radius `r` whose center slides c0 -> c1
    (set_progress) -- it tracks the trapezoid/circle intersection. Fades via set_alpha."""

    def __init__(self, ax, center, radius, c_fix, r_fix, c0, c1, r, alpha=1.0, **style):
        self.center, self.radius = np.asarray(center, float), radius
        self.c_fix, self.r_fix = np.asarray(c_fix, float), r_fix
        self.c0, self.c1, self.r = np.asarray(c0, float), np.asarray(c1, float), r
        self.base, self._opacity = alpha, 1.0
        self.patch = patches.Arc(self.center, 2 * radius, 2 * radius, alpha=0, **style)
        self.set_progress(0.0)
        ax.add_patch(self.patch)

    def set_progress(self, p):
        c = lerp(self.c0, self.c1, float(np.clip(p, 0, 1)))
        trap = trapezoid_between(self.c_fix, self.r_fix, c, self.r)
        self.patch.theta1, self.patch.theta2 = arc_in_polygon(self.center, self.radius, trap)

    def set_alpha(self, a):
        self._opacity = float(np.clip(a, 0, 1))
        self.patch.set_alpha(self.base * self._opacity)


# --- timeline ---------------------------------------------------------------
# A tween is (setter, from, to); a stage plays a list of them over `frames`.

def grow(actor):      return (actor.set_progress, 0.0, 1.0)   # build up / fade in
def fade_in(actor):   return (actor.set_alpha, 0.0, 1.0)
def fade_out(actor):  return (actor.set_alpha, 1.0, 0.0)

def stage(frames, *tweens):  return dict(frames=frames, tweens=list(tweens))
def pause(frames):           return dict(frames=frames, tweens=[])


def play(timeline, frame):
    """Set every animated value to what it should be at the given global frame."""
    values = {}                                    # setter -> value (last write wins)
    f = frame
    for st in timeline:
        n = st['frames']
        if f < n:                                  # inside this stage now
            e = ease(f / max(n - 1, 1))
            for setter, a, b in st['tweens']:
                values[setter] = lerp(a, b, e)
            break
        f -= n
        for setter, a, b in st['tweens']:          # finished stage -> hold at end
            values[setter] = b
    for setter, v in values.items():
        setter(v)


# --- scene / render ---------------------------------------------------------

def render(fig, timeline, filename, fps=30):
    total = sum(st['frames'] for st in timeline)
    ani = FuncAnimation(fig, lambda f: play(timeline, f), frames=total,
                        interval=1000 // fps, blit=False)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    ani.save(PLOTS_DIR / filename, writer='pillow', fps=fps)
    return ani

