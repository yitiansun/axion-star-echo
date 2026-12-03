import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt

from ase import DATA_DIR
from ase.plot import common as plot
from ase import physics as phys
from ase.source import CAS_A, CYG_A
from ase.telescope import CHIME, CHORD


def main(**kwargs):
    #=== config ===
    COLORS = {'Cas A': 'limegreen', 'Cyg A': 'blueviolet'}
    SKAII_ONLY_BANDS = [(1.73e3, 4e3), (12.5e3, 50e3)] # [MHz]
    LW = {'Cas A': 3, 'Cyg A': 2, 'Sun': 2}
    #==============

    fig, ax = plt.subplots(figsize=(6, 4))

    nu, S = np.loadtxt(DATA_DIR / "flux_sun.txt", delimiter=" ", unpack=True) # [MHz], [Jy]
    ax.plot(nu, S, color='C0', label="Active Sun", lw=LW['Sun'])

    # solid where the Perley & Butler 2017 fit holds, dotted where extrapolated
    nu = np.geomspace(5e1, 5e4, 400) * u.MHz
    for src in [CYG_A, CAS_A]:
        S = src.flux(nu).to_value(u.Jy)
        valid = (nu >= src.nu_min) & (nu <= src.nu_max)
        ax.plot(nu.value, S, color=COLORS[src.name], ls=':', lw=2)
        ax.plot(nu.value[valid], S[valid], color=COLORS[src.name], label=src.name, lw=LW[src.name])

    # CHIME and CHORD band
    ax.axvspan(CHIME.nu_min.to_value(u.MHz), CHIME.nu_max.to_value(u.MHz), color='orange', alpha=0.2, lw=0)
    ax.axvspan(CHORD.nu_min.to_value(u.MHz), CHORD.nu_max.to_value(u.MHz), color='orange', alpha=0.2, lw=0)
    for nu_lo, nu_hi in SKAII_ONLY_BANDS:
        ax.axvspan(nu_lo, nu_hi, color='C0', alpha=0.2, lw=0)

    ax.set(xscale='log', yscale='log', xlim=(50, 5e4), ylim=(1e1, 1e9))
    ax.set(xlabel=r"$\nu$ [MHz]", ylabel="Flux [Jy]")
    ax_top = ax.secondary_xaxis('top', functions=(phys.m_a_from_nu_dimless, phys.nu_from_m_a_dimless))
    ax_top.set_xlabel(r"$m_a$ [eV]", labelpad=8)
    ax.legend(loc='lower left', frameon=False)
    plot.savefig(fig, "flux.pdf", bbox_inches='tight', dpi=300)
    plt.close(fig)