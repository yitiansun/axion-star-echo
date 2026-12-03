import matplotlib.pyplot as plt

from ase import LIMITS_DIR
from ase.plot import common as plot
from ase import physics as phys
from ase.utils import load_npy


#=== config ===
LEGEND = dict(fontsize=12, handlelength=1.5, labelspacing=0.5)
COLORS = {'ALP': 'C0', 'QCD': 'k'}
#==============


def plot_best(limits):
    ma_s = phys.m_a_from_nu_dimless(limits['nu_s'].value)

    fig, ax = plt.subplots(figsize=(6, 5))
    for axion, color in COLORS.items():
        ax.plot(ma_s, limits[(axion, 'SKA1')], color=color, ls='-', label=f'{axion} SKA-I LOW + MID')
        ax.plot(ma_s, limits[(axion, 'SKA2')], color=color, ls='--', label=f'{axion} SKA-II')
    plot.gagg_ax(ax)
    plot.existing_limits(ax)
    plot.QCDAxion(ax, KSVZ_label_mass=1e-4, DFSZ_label_mass=2e-4, fs=12, label_rot_angle=29)
    ax.set(xlim=(1e-7, 1e-3), ylim=(1e-14, 1e-8))
    ax.legend(loc='upper left', frameon=False, labelcolor='w', **LEGEND)
    fig.tight_layout()
    plot.savefig(fig, "sens-best.pdf")
    plt.close(fig)


def plot_best_px(limits):
    ma_s = phys.m_a_from_nu_dimless(limits['nu_s'].value)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(ma_s, limits[('ALP', 'p')], color='k', label='ALP')
    axs[0].plot(ma_s, limits[('QCD', 'p')], color='gray', label='QCD')
    axs[0].plot(ma_s, limits[('QCD-string', 'p')], color='gray', ls='--', label=r'QCD ($f_\star=0.1$)')
    axs[0].set(ylabel=r"Campaign probability $p$ within $x_\mathrm{best}$")
    axs[0].legend(loc='upper left', frameon=False, **LEGEND)
    for axion, color in COLORS.items():
        axs[1].plot(ma_s, limits[(axion, 'x_d_best')], color=color, label=axion)
    axs[1].axhline(1, color='k', ls=':', lw=1) # below 1 AU: outside the far-field treatment
    axs[1].set(ylabel=r"Best $x_d$ [AU]")
    axs[1].legend(frameon=False, **LEGEND)
    for ax in axs:
        ax.set(xscale='log', yscale='log', xlim=(1e-7, 1e-3), xlabel=r"$m_a$ [eV]")
    fig.tight_layout()
    plot.savefig(fig, "sens-best-px.pdf")
    plt.close(fig)


def main(paper_only=False):

    limits = load_npy(LIMITS_DIR / "limits_sun_ska_best.npy")

    plot_best(limits)
    if not paper_only:
        plot_best_px(limits)
