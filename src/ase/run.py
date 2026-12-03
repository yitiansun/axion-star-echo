"""Generate the data in outputs/limits/. Each dndx_ref file is reused if its saved config
matches the one requested here, and recomputed otherwise. The config does not capture the
telescope or physics constants, so pass --regen after changing those (sun_ska and
sun_driftscan; sun_ska_best reads the file sun_ska writes).

    uv run python -m ase.run {sun_ska,sun_ska_best,distant_ska,sun_driftscan,all} [--regen]

Every limits file is a dict with 'p_s' and 'nu_s' (plus 'thetai_s' for sun_ska), and
g_agg [1/GeV] at (axion, tel.name), of shape ([thetai,] p, nu).
"""
import argparse

import numpy as np
from astropy import units as u

from ase import LIMITS_DIR
from ase import physics as phys, sensitivity as sens
from ase.phase_space import DriftScanPhaseSpace, PointingPhaseSpace
from ase.source import SUN, DISTANT_SOURCES
from ase.telescope import SKA1, SKA2, CHIME, CHORD, CHORD_ZENITH
from ase.utils import save_npy, load_npy

NU_SKA = np.geomspace(50+1, 48000-1, 50) * u.MHz
NU_DRIFTSCAN = {
    CHIME: np.geomspace(400, 800, 12) * u.MHz,
    CHORD: np.geomspace(300, 1500, 20) * u.MHz,
    CHORD_ZENITH: np.geomspace(300, 1500, 20) * u.MHz,
}


def same_config(a, b):
    """Whether two phase-space configs (dicts of numbers, arrays, Quantities, dicts) agree."""
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() \
            and all(same_config(a[k], b[k]) for k in a)
    return np.shape(a) == np.shape(b) and bool(np.allclose(a, b, rtol=1e-10, atol=0))


def load_or_evaluate(ps, fn, regen, **evaluate_kwargs):
    """Sets ps.dndx_ref from fn if its config matches ps; otherwise evaluates ps and saves it to fn."""
    if fn.exists() and not regen:
        saved = load_npy(fn)
        if same_config(saved['config'], ps.config()):
            ps.dndx_ref = saved['dndx_ref']
            return ps
        print(f"{fn.name}: config changed, recomputing")
    ps.evaluate(**evaluate_kwargs)
    ps.save(fn)
    return ps


def sun_ska(regen=False):
    psi = PointingPhaseSpace(
        SKA1,
        xds_min=1, xds_max=1e6, n_xds=1000,
        thetai_s=np.deg2rad(np.array([-30, -15, 0, 15, 30])),
        nu_s=NU_SKA,
        avintg_kwargs=dict(n_x=32, n_yz=64)
    )
    load_or_evaluate(psi, LIMITS_DIR / "dndx_ref_sun_ska.npy", regen, VMAP_DIM=2)

    limits = {'p_s': sens.P_S, 'nu_s': psi.nu_s, 'thetai_s': psi.thetai_s}
    for tel in [SKA1, SKA2]:
        lim = [sens.scan_gagg_limit_ref(psi.xd_s * u.AU, psi.n_ref[:, i_thetai, :],
                                        lambda *args: sens.T_OBS_SUN, SUN, tel, psi.nu_s)
               for i_thetai in range(len(psi.thetai_s))]
        for axion in sens.AXIONS:
            limits[(axion, tel.name)] = np.stack([l[axion] for l in lim])
    save_npy(LIMITS_DIR / "limits_sun_ska.npy", limits)


def sun_ska_best():
    psi = PointingPhaseSpace.from_file(LIMITS_DIR / "dndx_ref_sun_ska.npy", SKA1)
    i_thetai = int(np.argmin(np.abs(psi.thetai_s))) # anti-solar pointing
    save_npy(LIMITS_DIR / "limits_sun_ska_best.npy",
             sens.scan_gagg_best(psi.nu_s, SUN, (SKA1, SKA2), psi.xd_s * u.AU, psi.n_ref[:, i_thetai, :]))


def distant_ska():
    for src in DISTANT_SOURCES.values():
        limits = {'p_s': sens.P_S, 'nu_s': NU_SKA}
        for tel in [SKA1, SKA2]:
            lim = sens.scan_gagg_limit_distant(src, tel, NU_SKA)
            limits |= {(axion, tel.name): lim[axion] for axion in sens.AXIONS}
        save_npy(LIMITS_DIR / f"limits_{src.name.replace(' ', '').lower()}_ska.npy", limits)


def sun_driftscan(regen=False):
    for tel, nu_s in NU_DRIFTSCAN.items():
        dps = DriftScanPhaseSpace(tel, nu_s, xds_min=1, xds_max=1e6, n_xds=400)
        load_or_evaluate(dps, LIMITS_DIR / f"dndx_ref_sun_{tel.name.lower()}.npy", regen)

        def t_obs(x, m_a, axion, tel=tel):
            return tel.t_transit(phys.nu_from_m_a(m_a))
        lim = sens.scan_gagg_limit_ref(dps.xd_s * u.AU, dps.n_ref, t_obs, SUN, tel, dps.nu_s)
        limits = {'p_s': sens.P_S, 'nu_s': dps.nu_s}
        limits |= {(axion, tel.name): lim[axion] for axion in sens.AXIONS}
        save_npy(LIMITS_DIR / f"limits_sun_{tel.name.lower()}.npy", limits)


RUNS = {
    'sun_ska': sun_ska,
    'sun_ska_best': sun_ska_best,
    'distant_ska': distant_ska,
    'sun_driftscan': sun_driftscan,
}
REGEN_RUNS = {'sun_ska', 'sun_driftscan'} # runs that compute a dndx_ref file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("type", choices=[*RUNS, "all"])
    parser.add_argument("--regen", action="store_true", help="recompute dndx_ref files even if they exist")
    args = parser.parse_args()
    if args.regen and args.type not in (*REGEN_RUNS, "all"):
        parser.error(f"--regen only applies to {sorted(REGEN_RUNS)} or all")

    for name, run in RUNS.items():
        if args.type in (name, "all"):
            run(regen=args.regen) if name in REGEN_RUNS else run()


if __name__ == "__main__":
    main()
