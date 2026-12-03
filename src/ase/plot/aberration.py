"""Aberration simluation"""

import numpy as np
from astropy import units as u
from astropy import constants as c
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from ase.plot import common as plot


class Line:
    def __init__(self, k, b):
        self.k = k
        self.b = b

    def __call__(self, x):
        return self.k * x + self.b


def line_from_points(p1, p2):
    k = (p2[1] - p1[1]) / (p2[0] - p1[0])
    return Line(k, p1[1] - k * p1[0])


def echo_point(l, r):
    """Left intersection of line l with the circle of radius r about the origin."""
    a, b, d = 1 + l.k**2, 2 * l.k * l.b, l.b**2 - r**2
    x = (-b - np.sqrt(b**2 - 4*a*d)) / (2*a)
    return np.array([x, l(x)])


def echo_line(v_AS, x_echo, l_in):
    """Echo ray through x_echo of the incoming ray l_in, off a star moving at v_AS."""
    t = np.arctan(l_in.k) + np.pi
    vx, vy = v_AS
    eta = (1 - vx**2 - vy**2) / (1 - vx*np.cos(t) - vy*np.sin(t))
    k = (vy - eta * np.sin(t) / 2) / (vx - eta * np.cos(t) / 2)
    return Line(k, x_echo[1] - k * x_echo[0])


def main(**kwargs):
    #=== config ===
    ANGLE_V = np.deg2rad(30)
    V_AS_MAG = 220/3e5 # [km/s / km/s]
    X_DS = 1000 # [AU]
    R_SUN = 10 * c.R_sun.to(u.AU).value # [AU]
    R_AS = X_DS * R_SUN # [AU]
    #==============

    x_sun = np.array([0, 0])
    x_AS = np.array([-X_DS, 0])
    x_tele = x_sun + np.array([-1, 0]) # anti-solar, at 1 AU
    v_AS = V_AS_MAG * np.array([np.cos(ANGLE_V), np.sin(ANGLE_V)])

    fig, ax = plt.subplots()
    x = np.linspace(-4, 1.5, 3)

    for pole in [1, -1]:
        l_in = line_from_points(x_sun + np.array([0, pole]) * R_SUN, x_tele)
        l_echo = echo_line(v_AS, echo_point(l_in, X_DS), l_in)
        ax.plot(x, l_echo(x), 'r', lw=0.3)
        ax.plot(x, l_in(x), 'k', lw=0.3)

    ax.add_patch(patches.Circle(x_sun, 1, edgecolor='k', facecolor='none', linewidth=1))
    ax.add_patch(patches.Circle(x_sun, X_DS, edgecolor='gray', facecolor='none', linewidth=1))
    ax.add_patch(patches.Circle(x_AS, R_AS, edgecolor='none', facecolor='k', alpha=0.2))
    ax.add_patch(patches.Circle(x_sun, R_SUN, edgecolor='k', facecolor='none', linewidth=1))

    # shifted image
    x_sun_shifted = x_sun + 2 * v_AS * X_DS
    ax.add_patch(patches.Circle(x_sun_shifted, R_SUN, edgecolor='r', facecolor='none', linewidth=1, ls='--'))

    m = 5
    ax.arrow(x_AS[0], x_AS[1], v_AS[0]*m, v_AS[1]*m, head_width=0.1, length_includes_head=True)

    ax.set(xlim=(-4, 1.5), ylim=(-1.5, 1.5), aspect=1)
    plot.savefig(fig, "aberration.pdf", bbox_inches='tight')
