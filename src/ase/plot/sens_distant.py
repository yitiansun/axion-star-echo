import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

from ase import LIMITS_DIR
from ase.plot import common as plot
from ase import physics as phys
from ase.utils import load_npy


#=== config ===
LS_P = {0.95: ':', 0.1: '--', 0.001: '-'}
I_THETAI_0 = 2
COLORS = {'Sun': 'k', 'Cas A': 'limegreen', 'Cyg A': 'blueviolet'}
#==============

def plot_distant(limits, limits_distant, i_thetai):
    """SKA-II sensitivity for the Sun, Cas A, and Cyg A: ALP, QCD, and QCD-string panels."""
    ma_s = phys.m_a_from_nu_dimless(limits['nu_s'].value)
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for i_ax, (ax, axion) in enumerate(zip(axs, ['ALP', 'QCD', 'QCD-string'])):
        i_p_s = [np.argmin(np.abs(limits['p_s'] - p)) for p in LS_P]
        g_s = {'Sun': limits[(axion, 'SKA2')][i_thetai, i_p_s]}
        for name, d in limits_distant.items():
            g_s[name] = d[(axion, 'SKA2')][i_p_s]
        for name, gs in g_s.items():
            for g, ls in zip(gs, LS_P.values()):
                ax.plot(ma_s, np.where(g == 0, np.nan, g), color=COLORS[name], ls=ls, label=name if ls == '-' else None,
                        path_effects=[pe.SimpleLineShadow(offset=(0, -0.5), shadow_color='white', alpha=0.5), pe.Normal()])
        plot.gagg_ax(ax, ylabel=(i_ax == 0))
        ax.set(xlim=(1e-7, 1e-3), ylim=(1e-13, 1e-7))
        plot.existing_limits(ax)
    for ax in axs[1:]:
        plot.QCDAxion(ax)
    plot.panel_label(axs[0], 'SKA-II ALP')
    plot.panel_label(axs[1], r'SKA-II QCD (Fiducial $f_\star$)')
    plot.panel_label(axs[2], r'SKA-II QCD ($f_\star=0.1$)')

    axs[0].legend(frameon=False, loc='lower right')
    h = [Line2D([], [], color='w', ls=ls, label=f"$p={p}$") for p, ls in reversed(LS_P.items())]
    axs[1].legend(handles=h, frameon=False, loc='upper right', labelcolor='w')
    fig.tight_layout()
    plot.savefig(fig, "sens-distant.pdf", dpi=300)
    plt.close(fig)


def main(**kwargs):

    limits_sun = load_npy(LIMITS_DIR / "limits_sun_ska.npy")
    limits_distant = {
        'Cas A': load_npy(LIMITS_DIR / "limits_casa_ska.npy"),
        'Cyg A': load_npy(LIMITS_DIR / "limits_cyga_ska.npy"),
    }
    plot_distant(limits_sun, limits_distant, I_THETAI_0)
