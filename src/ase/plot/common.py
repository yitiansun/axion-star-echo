import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from ase import DATA_DIR, PLOTS_DIR
from ase import physics as phys
from ase import sensitivity as sens


_LIMITS_DIR = DATA_DIR / "limits-AxionPhoton"


purple = np.array(mpl.colors.to_rgba("mediumpurple"))
blue = np.array(mpl.colors.to_rgba("cornflowerblue"))
green = np.array(mpl.colors.to_rgba("mediumseagreen"))
white = np.array([1, 1, 1, 1])
black = np.array([0, 0, 0, 1])

def ccmap_b(x):
    color1 = blue * 0.3 + black * 0.7
    color2 = blue * 0.6 + white * 0.4
    color = color1 * x + color2 * (1 - x)
    return tuple(color)
def ccmap_g(x):
    color1 = green * 0.3 + black * 0.7
    color2 = green * 0.6 + white * 0.4
    color = color1 * x + color2 * (1 - x)
    return tuple(color)


#===== g_agg limit plots =====

_EXISTING_LIMITS = { # file in _LIMITS_DIR: (label, color), in drawing order
    'Haloscopes': ('Haloscopes', plt.cm.binary(0.15)),
    'PulsarPolarCap': ('Pulsar polar cap', ccmap_b(0.0)),
    'MWDPolarisation_KeckLick': ('MWD polarisation', ccmap_b(0.4)),
    'NuSTAR_Sun': ('NuSTAR', plt.cm.binary(0.5)),
    'BulletCluster': ('Bullet cluster', ccmap_g(0.0)),
    'NeutronStars_combined': ('Neutron stars', ccmap_g(0.4)),
    'CAST': ('CAST', plt.cm.binary(0.75)),
}

def savefig(fig, name, **kwargs):
    """Save fig as name in PLOTS_DIR, creating the folder if needed."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / name, **kwargs)
    print(f"wrote {PLOTS_DIR / name}")

def gagg_ax(ax, ylabel=True, nu_axis=True):
    """Log m_a vs g_agg axes, with nu on a secondary top axis if nu_axis."""
    ax.set(xscale='log', yscale='log', xlabel=r"$m_a$ [eV]")
    if ylabel:
        ax.set_ylabel(r"$g_{a\gamma\gamma}$ [GeV$^{-1}$]")
    if nu_axis:
        ax_top = ax.secondary_xaxis('top', functions=(phys.nu_from_m_a_dimless, phys.m_a_from_nu_dimless))
        ax_top.set(xlabel=r"$\nu$ [MHz]")

def panel_label(ax, text):
    ax.text(0.05, 0.9, text, transform=ax.transAxes, fontsize=14, color='w')

def existing_limits(ax):
    for fn, (_, color) in _EXISTING_LIMITS.items():
        m_a, g = np.loadtxt(_LIMITS_DIR / f"{fn}.txt", unpack=True)
        ax.fill_between(m_a, g, 1, color=color, ec='none')

def existing_limits_handles(fns=tuple(_EXISTING_LIMITS)):
    return [Patch(fc=_EXISTING_LIMITS[fn][1], ec='none', label=_EXISTING_LIMITS[fn][0]) for fn in fns]

def existing_limits_legends(axs):
    left = ['PulsarPolarCap', 'MWDPolarisation_KeckLick', 'BulletCluster', 'NeutronStars_combined', 'NuSTAR_Sun', 'CAST']
    right = ['Haloscopes']
    axs[0].add_artist(axs[0].legend(handles=existing_limits_handles(left),  frameon=False, loc=(0.02, 0.02), ncol=3, columnspacing=1.0))
    axs[1].add_artist(axs[1].legend(handles=existing_limits_handles(right), frameon=False, loc=(0.02, 0.02), ncol=1))

def QCDAxion(
    ax,C_logwidth=10,KSVZ_on=True,DFSZ_on=True,cmap=mpl.cm.YlOrBr,fs=18,RescaleByMass=False,text_on=True,
    thick_lines=False,C_center=1,C_width=0.8,
    C_upper = 44/3-1.92,C_lower = abs(5/3-1.92),level_max = 4,nlevels=20,alpha=0.2,line_color='#a35c2f',
    KSVZ_label_mass=1e-8,DFSZ_label_mass=5e-8,vmax=0.9, label_rot_angle=0
):
    """From AxionLimit github https://github.com/cajohare/AxionLimits/blob/master/PlotFuncs.py"""
    if RescaleByMass:
        rs1 = 1.0
        rs2 = 0.0
    else:
        rs1 = 0.0
        rs2 = 1.0

    ## QCD Axion band:
    g_min,g_max = ax.get_ylim()
    m_min,m_max = ax.get_xlim()

    # Mass-coupling relation
    def g_x(C_ag,m_a):
        return 2e-10*C_ag*m_a
    KSVZ = 1.92
    DFSZ = 0.75

    if rs1==0:

        # QCD axion hadronic band
        m = np.array([1e-30,1e20])
        ga = 2e-10*m
        cols = cmap(np.linspace(0.1,0.45,nlevels))
        levels = (np.linspace(1,np.sqrt(level_max),nlevels))**2
        for i in range(nlevels-1):
            ax.fill_between(m,C_upper*ga/levels[i],C_lower*ga*levels[i],alpha=alpha,color=cols[i,:],zorder=-1000,lw=0)

        # QCD Axion models
        rot = 45.0
        trans_angle = plt.gca().transData.transform_angles(np.array((rot,)),np.array([[0, 0]]))[0]
        m2 = np.array([1e-9,5e-8])
        if KSVZ_on:
            if thick_lines:
                ax.plot(m,g_x(KSVZ,m),'-',linewidth=5,color='k',zorder=0)
                ax.plot(m,g_x(KSVZ,m),'-',linewidth=3,color=line_color,zorder=0)
            else:
                ax.plot(m,g_x(KSVZ,m),'-',linewidth=2,color=line_color,zorder=0)
            if text_on:
                ax.text(KSVZ_label_mass,g_x(KSVZ,KSVZ_label_mass)*1.1,r'{\bf KSVZ}',fontsize=fs,rotation=label_rot_angle,color=line_color,ha='left',va='bottom',rotation_mode='anchor',clip_on=True)
        if DFSZ_on:
            if thick_lines:
                ax.plot(m,g_x(DFSZ,m),'-',linewidth=5,color='k',zorder=0)
                ax.plot(m,g_x(DFSZ,m),'-',linewidth=3,color=line_color,zorder=0)
            else:
                ax.plot(m,g_x(DFSZ,m),'-',linewidth=2,color=line_color,zorder=0)
            if text_on:
                ax.text(DFSZ_label_mass,g_x(DFSZ,DFSZ_label_mass)/1.3,r'{\bf DFSZ}',fontsize=fs,rotation=label_rot_angle,color=line_color,ha='left',va='top',rotation_mode='anchor',clip_on=True)
    else:
        # QCD axion hadronic band
        m = np.array([1e-30,1e20])
        ga = 2e-10*m
        cols = cmap(np.linspace(0.1,0.45,nlevels))
        levels = (np.linspace(1,np.sqrt(level_max),nlevels))**2
        for i in range(nlevels-1):
            ax.fill_between(m,C_upper/levels[i],C_lower*levels[i],alpha=alpha,color=cols[i,:],zorder=-1000,lw=0)

        if DFSZ_on:
            if thick_lines:
                ax.plot([m_min,m_max],[0.75,0.75],'-',lw=5,color=line_color)
                ax.plot([m_min,m_max],[0.75,0.75],'-',lw=3,color=line_color)
            else:
                ax.plot([m_min,m_max],[0.75,0.75],'-',lw=2,color=line_color)
            if text_on:
                ax.text(DFSZ_label_mass,0.75/3,r'{\bf DFSZ II}',fontsize=fs,color=line_color,clip_on=True)

        if KSVZ_on:
            if thick_lines:
                ax.plot([m_min,m_max],[1.92,1.92],'-',lw=5,color=line_color)
                ax.plot([m_min,m_max],[1.92,1.92],'-',lw=3,color=line_color)
            else:
                ax.plot([m_min,m_max],[1.92,1.92],'-',lw=2,color=line_color)
            if text_on:
                ax.text(KSVZ_label_mass,0.75/3,r'{\bf KSVZ}',fontsize=fs,color=line_color,clip_on=True)
    return

#===== CDF plots =====

def cdf_axes(x_min, x_max):
    """Two panels sharing x: linear CDF on top, log CDF below."""
    fig, axs = plt.subplots(2, 1, figsize=(5.5, 5.5), sharex=True)
    axs[0].set(xscale='log', xlim=(x_min, x_max), ylim=(0, 1), ylabel=r'$P(x_\mathrm{nearest}<x)$')
    axs[1].set(yscale='log', ylim=(0.5e-3, 1), ylabel=r'$P(x_\mathrm{nearest}<x)$',
               xlabel=r'Distance $x$ [AU]')
    return fig, axs


def p_lines(axs, x_label):
    """Dashed sens.P_S levels on both panels, labelled at x_label (axes fraction)."""
    for i, p in enumerate(sens.P_S):
        color = plt.cm.viridis(i / len(sens.P_S))
        for ax, labelled in zip(axs, [p >= 0.1, p < 0.95]):
            ax.axhline(p, color=color, ls='--', lw=1.5, zorder=-1, alpha=0.5)
            if labelled:
                ax.text(x_label, p, r'$1-e^{-1}$' if np.isclose(p, 0.63212) else str(p), color=color, transform=ax.get_yaxis_transform(),
                        ha='center', va='center', fontsize=10, bbox=dict(fc='white', ec='none', pad=1))


#===== preprocessing =====

def combine_limits(files, out_file, eps=1e-10):
    """Combine axion-photon limits into one lowest-g envelope and save it.

    Each limit is interpolated (log-log) onto the pooled mass grid, with g = 1
    (no constraint) outside its mass range; the envelope is the minimum g at
    each mass. Each limit excludes ``fill_between(m_a, g, 1)``.

    Args:
        files: Paths of limit files: two columns (m_a [eV], g [GeV^-1]),
            m_a ascending, ``#`` comments allowed.
        out_file: Path of the combined table to write.
        eps: Fractional mass offset used to break ties and close the edges.

    Returns:
        ``(m_a, g)``: the pooled mass grid [eV] and the envelope [GeV^-1].
    """
    curves = []
    for f in files:
        m, g = np.loadtxt(f, unpack=True, comments="#")
        m, g = np.atleast_1d(m).astype(float), np.atleast_1d(g).astype(float)
        # Repeated masses (vertical polygon edges) break np.interp: nudge them
        # apart so m is strictly increasing.
        for i in range(1, len(m)):
            if m[i] <= m[i - 1]:
                m[i] = m[i - 1] * (1 + eps)
        # Close to g = 1 just outside the range so the envelope drops vertically
        # at the edges instead of ramping toward another limit across a gap.
        m = np.concatenate([[m[0] * (1 - eps)], m, [m[-1] * (1 + eps)]])
        g = np.concatenate([[1.0], g, [1.0]])
        curves.append((m, g))

    m_a = np.unique(np.concatenate([m for m, _ in curves]))
    g = np.ones_like(m_a)
    for m, gi in curves:
        # left/right = 0 in log10 -> g = 1 outside the limit's range.
        interp = 10 ** np.interp(np.log10(m_a), np.log10(m), np.log10(gi),
                                 left=0.0, right=0.0)
        g = np.minimum(g, interp)

    np.savetxt(out_file, np.column_stack([m_a, g]), header="m_a [eV]  g_agg [GeV^-1]")
    return m_a, g