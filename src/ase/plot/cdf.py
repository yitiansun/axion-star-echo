import numpy as np
import matplotlib.pyplot as plt

from ase import LIMITS_DIR
from ase.plot import common as plot
from ase import physics as phys
from ase.phase_space import PointingPhaseSpace
from ase.telescope import SKA1


def main(**kwargs):
    psi = PointingPhaseSpace.from_file(LIMITS_DIR / "dndx_ref_sun_ska.npy", SKA1)
    psi.evaluate_dists(ratio=float((phys.n_star(phys.m_a_ref, axion='ALP') / phys.n_star_ref).to(1)))

    fig, axs = plot.cdf_axes(1e1, 1e4)
    for i, thetai in enumerate(psi.thetai_s):
        color = 'k' if thetai == 0 else plt.cm.managua([0.0, 0.2, 0.5, 0.7, 0.9][i])
        axs[0].plot(psi.xds_s - phys.x_s_sun_AU, psi.cdf[:, i, 0], color=color, label=rf'${np.rad2deg(thetai):.0f}^\circ$')
        axs[1].plot(psi.xds_s - phys.x_s_sun_AU, psi.cdf[:, i, 0], color=color)
    axs[0].legend(title=r'Pointing $\theta_i$', frameon=False, loc=(0.75, 0.15))
    plot.p_lines(axs, 0.13)

    fig.tight_layout()
    plot.savefig(fig, "cdf.pdf", bbox_inches='tight', dpi=300)
    plt.close(fig)
