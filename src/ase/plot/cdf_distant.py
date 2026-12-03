import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt

from ase import LIMITS_DIR
from ase.plot import common as plot
from ase import physics as phys
from ase.phase_space import PointingPhaseSpace
from ase.source import CAS_A, CYG_A
from ase.telescope import SKA1


def main(**kwargs):
    #=== config ===
    M_A, AXION = 1 * u.ueV, 'QCD'
    I_THETAI = 2 # anti-solar pointing
    COLORS = {'Sun': 'k', 'Cas A': 'limegreen', 'Cyg A': 'blueviolet'}
    #==============

    psi = PointingPhaseSpace.from_file(LIMITS_DIR / "dndx_ref_sun_ska.npy", SKA1)
    psi.evaluate_dists(ratio=float((phys.n_star(M_A, axion=AXION) / phys.n_star_ref).to(1)))
    i_nu = int(np.argmin(np.abs(psi.nu_s - phys.nu_from_m_a(M_A))))
    x = psi.xds_s - phys.x_s_sun_AU # [AU]

    n_s = {'Sun': psi.n[:, I_THETAI, i_nu]}
    for src in [CAS_A, CYG_A]:
        n_s[src.name] = np.cumsum((src.dndx(x * u.AU, M_A, axion=AXION) * psi.dx_s * u.AU).to(1).value)

    fig, axs = plot.cdf_axes(1e1, 1e6)
    for name, n in n_s.items():
        cdf = 1 - np.exp(-n)
        axs[0].plot(x, cdf, color=COLORS[name])
        axs[1].plot(x, cdf, color=COLORS[name], label=name)

    axs[1].legend(loc=(0.70, 0.05), facecolor='w', framealpha=0.8, edgecolor='none')
    plot.p_lines(axs, 0.1)

    fig.tight_layout()
    plot.savefig(fig, "cdf-distant.pdf", bbox_inches='tight', dpi=300)
    plt.close(fig)
