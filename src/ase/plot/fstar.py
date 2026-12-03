import matplotlib.pyplot as plt

from ase.plot import common as plot
from ase import physics as phys


def main(**kwargs):
    #=== config ===
    COLOR_QCD, COLOR_ALP = 'goldenrod', 'C0'
    #==============

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(phys._m_a_QCD, phys._f_star_QCD, color=COLOR_QCD, label=r"QCD axion star; Fiducial $f_{\star}(m_a)$")
    ax.plot([1e-7, 1e-5], [0.1, 0.1], color=COLOR_QCD, ls='--', label=r"QCD axion star; Strings $f_{\star} = 0.1$")
    ax.plot([1e-7, 1e-5], [0.4, 0.4], color=COLOR_ALP, label=r"ALP star $f_{\star} = 0.4$")
    ax.axvspan(phys.m_a_QCD_max.value, 1e-4, fc='gray', alpha=0.4, ec='none')

    ax.set(xscale='log', yscale='log', xlim=(1e-7, 1e-5), ylim=(1e-4, 1))
    ax.set(xlabel=r"$m_a$ [eV]", ylabel=r"Fraction of dark matter $f_{\star}$")
    ax.legend(loc='lower left', frameon=False)
    plot.savefig(fig, "fstar.pdf", bbox_inches='tight', dpi=300)
    plt.close(fig)
