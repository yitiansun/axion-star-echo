import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from ase import LIMITS_DIR
from ase.plot import common as plot
from ase import physics as phys
from ase.utils import load_npy


def setup_ax(ax, ylabel=True):
    plot.gagg_ax(ax, ylabel=ylabel)
    ax.set(xlim=(1e-6, 3e-5), ylim=(1e-12, 1e-7))
    for a in [ax, *ax.child_axes]: # the narrow range otherwise labels the minor ticks
        a.xaxis.set_minor_formatter(NullFormatter())
    plot.existing_limits(ax)


def plot_driftscan(limits, axion='ALP'):
    """p lines for CHIME and CHORD, as the SKA sensitivity figure."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for i_ax, (ax, tel) in enumerate(zip(axs, ['CHIME', 'CHORD'])):
        d = limits[tel]
        ma_s = phys.m_a_from_nu_dimless(d['nu_s'].value)
        p_s = d['p_s']
        for i_p in range(len(p_s)):
            color = mpl.colormaps['magma'](i_p / len(p_s))
            ax.plot(ma_s, d[(axion, tel)][i_p], color=color, label=f"$p={p_s[i_p]:.3f}$")
            if axion == 'QCD':
                ax.plot(ma_s, d[('QCD-string', tel)][i_p], color=color, ls=':', lw=1.4)
        setup_ax(ax, ylabel=(i_ax == 0))
        if axion == 'QCD':
            plot.QCDAxion(ax, text_on=False)
        plot.panel_label(ax, tel)

    h, l = axs[1].get_legend_handles_labels()
    axs[1].legend(h[::-1], l[::-1], frameon=False, loc='upper right', labelcolor='w')
    h = plot.existing_limits_handles()
    if axion == 'QCD':
        h += [Line2D([], [], color='k', label=r'Fiducial $f_\star$'),
              Line2D([], [], color='k', ls=':', lw=1.4, label=r'$f_\star=0.1$')]
    axs[0].legend(handles=h, frameon=False, loc='lower left', ncol=2, fontsize=10)

    fig.tight_layout()
    plot.savefig(fig, f"sens-driftscan-{axion}.pdf", dpi=300)
    plt.close(fig)


def plot_vs_ska(limits, ska):
    """Drift scans vs SKA-I pointed at the antisolar point."""
    ls_p = {0.001: '-', 0.1: '--', 0.95: ':'}
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    ma_ska = phys.m_a_from_nu_dimless(ska['nu_s'].value)
    for i_ax, (ax, axion) in enumerate(zip(axs, ['ALP', 'QCD', 'QCD-string'])):
        for p, ls in ls_p.items():
            i_p = np.argmin(np.abs(ska['p_s'] - p))
            g = ska[(axion, 'SKA1')][2, i_p].copy()
            g[g == 0] = np.nan
            ax.plot(ma_ska, g, color='k', ls=ls, label=r'SKA-I, $\theta_i=0$' if ls == '-' else None)
            for tel, color in [('CHIME', 'C0'), ('CHORD', 'gold')]:
                d = limits[tel]
                i_p = np.argmin(np.abs(d['p_s'] - p))
                ax.plot(phys.m_a_from_nu_dimless(d['nu_s'].value), d[(axion, tel)][i_p], color=color, ls=ls, label=tel if ls == '-' else None)
        setup_ax(ax, ylabel=(i_ax == 0))
    for ax in axs[1:]:
        plot.QCDAxion(ax, text_on=False)
    plot.panel_label(axs[0], 'ALP')
    plot.panel_label(axs[1], r'QCD (Fiducial $f_\star$)')
    plot.panel_label(axs[2], r'QCD ($f_\star=0.1$)')
    axs[0].legend(frameon=False, loc='upper right', labelcolor='w')
    h = [Line2D([], [], color='w', ls=ls, label=f"$p={p}$") for p, ls in reversed(ls_p.items())]
    axs[1].legend(handles=h, frameon=False, loc='upper right', labelcolor='w')
    fig.tight_layout()
    plot.savefig(fig, "sens-driftscan-vs-ska.pdf", dpi=300)
    plt.close(fig)


def plot_zenith(limits):
    """CHORD tracking the antisolar declination vs pointed at the zenith."""
    ls_p = {0.001: '-', 0.1: '--', 0.95: ':'}
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for i_ax, (ax, axion) in enumerate(zip(axs, ['ALP', 'QCD', 'QCD-string'])):
        for p, ls in ls_p.items():
            for tel, color, label in [('CHORD', 'gold', 'Antisolar'), ('CHORD-zenith', 'chocolate', 'Zenith')]:
                d = limits[tel]
                i_p = np.argmin(np.abs(d['p_s'] - p))
                ax.plot(phys.m_a_from_nu_dimless(d['nu_s'].value), d[(axion, tel)][i_p], color=color, ls=ls, label=label if ls == '-' else None)
        setup_ax(ax, ylabel=(i_ax == 0))
    for ax in axs[1:]:
        plot.QCDAxion(ax, text_on=False)
    plot.panel_label(axs[0], 'ALP')
    plot.panel_label(axs[1], r'QCD (Fiducial $f_\star$)')
    plot.panel_label(axs[2], r'QCD ($f_\star=0.1$)')
    axs[0].legend(title='Elevation', title_fontproperties={'size': 'medium'}, frameon=False, loc='upper right', labelcolor='w').get_title().set_color('w')
    h = [Line2D([], [], color='w', ls=ls, label=f"$p={p}$") for p, ls in reversed(ls_p.items())]
    axs[1].legend(handles=h, frameon=False, loc='upper right', labelcolor='w')
    fig.tight_layout()
    plot.savefig(fig, "sens-driftscan-chord-zenith.pdf", dpi=300)
    plt.close(fig)


def main(paper_only=False):

    limits = {tel: load_npy(LIMITS_DIR / f"limits_sun_{tel.lower()}.npy") for tel in ['CHIME', 'CHORD', 'CHORD-zenith']}
    limits_ska = load_npy(LIMITS_DIR / "limits_sun_ska.npy")

    if not paper_only:
        plot_driftscan(limits, axion='ALP')
        plot_driftscan(limits, axion='QCD')
        plot_driftscan(limits, axion='QCD-string')
    
    plot_vs_ska(limits, limits_ska)
    plot_zenith(limits)
