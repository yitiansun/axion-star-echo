"""Usage:
    uv run python -m ase.plot paper  # all paper plots
    uv run python -m ase.plot <module>
    uv run python -m ase.plot animation --frame 200  # one frame as png in outputs/tmp/, instead of the gif
"""
import argparse
import importlib

import matplotlib as mpl

from ase import ROOT_DIR

MODULES = ['aberration', 'animation', 'cdf', 'cdf_distant', 'flux', 'fstar',
           'sens_best', 'sens_distant', 'sens_driftscan', 'sens_ska']
PAPER_MODULES = ['cdf', 'cdf_distant', 'flux', 'fstar', 'sens_best', 'sens_distant',
                 'sens_driftscan', 'sens_ska']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("module", choices=["paper", *MODULES])
    parser.add_argument("--frame", type=int)
    args = parser.parse_args()
    if args.frame is not None and args.module != "animation":
        parser.error("frame only applies to animation")

    mpl.rc_file(ROOT_DIR / "matplotlibrc")
    if args.module == "paper":
        modules = PAPER_MODULES
        paper_only = True
    else:
        modules = [args.module]
        paper_only = False
        
    for module in modules:
        plot_main = importlib.import_module(f"ase.plot.{module}").main
        plot_main(args.frame) if module == "animation" else plot_main(paper_only=paper_only)


if __name__ == "__main__":
    main()
