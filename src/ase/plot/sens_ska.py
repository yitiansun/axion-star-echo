import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ase import LIMITS_DIR
from ase.plot import common as plot
from ase import physics as phys
from ase.utils import load_npy


#=== config ===
LS_P = {
    'ALP': {0.001: '-', 0.95: ':'}, # no p = 0.1, to reduce clutter
    'QCD': {0.001: '-', 0.1: '--', 0.95: ':'},
    'QCD-string': {0.001: '-', 0.1: '--', 0.95: ':'},
}
I_THETAI_0 = 2
COLORS = list(plt.cm.managua([0.0, 0.2, 0.5, 0.7, 0.9])) # as in cdf.py
COLORS[I_THETAI_0] = 'k'
#==============


def plot_ska(limits, axion, i_thetai):

    ma_s = phys.m_a_from_nu_dimless(limits['nu_s'].value)
    p_s = limits['p_s']

    fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for i_ax, (ax, ska, name) in enumerate(zip(axs, ['SKA1', 'SKA2'], ['SKA-I LOW + MID', 'SKA-II'])):
        for i_p, p in enumerate(p_s):
            color = mpl.colormaps['magma'](i_p / len(p_s))
            g = limits[(axion, ska)][i_thetai, i_p]
            ax.plot(ma_s, np.where(g == 0, np.nan, g), color=color, label=f"$p={p:.3f}$")
            if axion == 'QCD':
                ax.plot(ma_s, limits[('QCD-string', ska)][i_thetai, i_p], color=color, ls=':', lw=1.4)
        plot.gagg_ax(ax, ylabel=(i_ax == 0))
        ax.set(xlim=(1e-7, 1e-3), ylim=(1e-13, 1e-7))
        plot.existing_limits(ax)
        if axion == 'QCD':
            plot.QCDAxion(ax)
        plot.panel_label(ax, name)

    h, l = axs[0].get_legend_handles_labels()
    axs[1].add_artist(axs[1].legend(h[::-1], l[::-1], frameon=False, loc=(0.72, 0.02)))
    plot.existing_limits_legends(axs)
    if axion == 'QCD':
        h = [Line2D([], [], color='k', label=r'Fiducial $f_\star$'),
             Line2D([], [], color='k', ls=':', lw=1.4, label=r'$f_\star=0.1$')]
        axs[1].add_artist(axs[1].legend(handles=h, frameon=False, loc=(0.44, 0.02)))
    fig.tight_layout()
    plot.savefig(fig, f"sens-ska-{axion}-thetai{np.rad2deg(limits['thetai_s'][i_thetai]):.0f}.pdf", dpi=300)
    plt.close(fig)


def plot_thetais(limits, axion):

    ls_p = LS_P[axion]
    ma_s = phys.m_a_from_nu_dimless(limits['nu_s'].value)
    i_p_s = [np.argmin(np.abs(limits['p_s'] - p)) for p in ls_p]

    fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for i_ax, (ax, ska, name) in enumerate(zip(axs, ['SKA1', 'SKA2'], ['SKA-I LOW + MID', 'SKA-II'])):
        for i_thetai, thetai in enumerate(limits['thetai_s']):
            for i_p, ls in zip(i_p_s, ls_p.values()):
                g = limits[(axion, ska)][i_thetai, i_p]
                ax.plot(ma_s, np.where(g == 0, np.nan, g), color=COLORS[i_thetai], ls=ls,
                        label=rf'${np.rad2deg(thetai):.0f}^\circ$' if ls == '-' else None)
        plot.gagg_ax(ax, ylabel=(i_ax == 0))
        ax.set(xlim=(1e-7, 1e-3), ylim=(1e-13, 1e-7))
        plot.existing_limits(ax)
        if axion != 'ALP':
            plot.QCDAxion(ax)
        plot.panel_label(ax, name)

    h, l = axs[0].get_legend_handles_labels()
    frame = dict(frameon=True, facecolor='w', framealpha=0.7, edgecolor='none')
    axs[1].add_artist(axs[1].legend(h, l, title=r'Pointing $\theta_i$', loc=(0.80, 0.02), **frame))
    plot.existing_limits_legends(axs)
    h = [Line2D([], [], color='k', ls=ls, label=f"$p={p}$") for p, ls in ls_p.items()]
    axs[1].add_artist(axs[1].legend(handles=h, frameon=False, loc=(0.56, 0.02)))
    fig.tight_layout()
    plot.savefig(fig, f"sens-ska-thetais-{axion}.pdf", dpi=300)
    plt.close(fig)


def plot_thetais_ska1(limits):

    ma_s = phys.m_a_from_nu_dimless(limits['nu_s'].value)

    fig, axs = plt.subplots(1, len(LS_P), figsize=(5 * len(LS_P), 5), sharey=True)
    frame = dict(frameon=True, facecolor='w', framealpha=0.7, edgecolor='none')
    for i_ax, (ax, (axion, ls_p)) in enumerate(zip(axs, LS_P.items())):
        i_p_s = [np.argmin(np.abs(limits['p_s'] - p)) for p in ls_p]
        for i_thetai, thetai in enumerate(limits['thetai_s']):
            for i_p, ls in zip(i_p_s, ls_p.values()):
                g = limits[(axion, 'SKA1')][i_thetai, i_p]
                ax.plot(ma_s, np.where(g == 0, np.nan, g), color=COLORS[i_thetai], ls=ls,
                        label=rf'${np.rad2deg(thetai):.0f}^\circ$' if ls == '-' else None)
        plot.gagg_ax(ax, ylabel=(i_ax == 0))
        ax.set(xlim=(1e-7, 1e-3), ylim=(1e-13, 1e-7))
        plot.existing_limits(ax)
        if axion != 'ALP':
            plot.QCDAxion(ax)
        plot.panel_label(ax, r'QCD ($f_\star=0.1$)' if axion == 'QCD-string' else axion)
        if axion == 'QCD':
            ax.text(0.6, 0.9, r'(Fiducial $f_\star$)', transform=ax.transAxes, fontsize=14, color='w', ha='center')
        if i_ax == 0:
            ax.legend(title=r'Pointing $\theta_i$', loc='lower right', **frame)
        elif i_ax == 1:
            h = [Line2D([], [], color='k', ls=ls, label=f"$p={p}$") for p, ls in ls_p.items()]
            ax.legend(handles=h, loc='lower right', **frame)
    fig.tight_layout()
    plot.savefig(fig, "sens-ska-thetais-ska1.pdf", dpi=300)
    plt.close(fig)


def main(paper_only=False):

    limits = load_npy(LIMITS_DIR / "limits_sun_ska.npy")

    plot_ska(limits, 'ALP', I_THETAI_0)
    plot_ska(limits, 'QCD', I_THETAI_0)
    if not paper_only:
        plot_thetais(limits, 'ALP')
        plot_thetais(limits, 'QCD')
        plot_thetais(limits, 'QCD-string')
    plot_thetais_ska1(limits)
