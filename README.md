# Axion star echo

[![arXiv](https://img.shields.io/badge/arXiv-2612.XXXXX%20-green.svg)](https://arxiv.org/abs/2612.XXXXX)

<p align="center">
  <img src="assets/animation.gif" alt="Axion star echo animation">
</p>

Code and data for [Radio echoes of axion stars](https://arxiv.org/abs/2611.XXXXX).

To regenerate data and plots (requires [uv](https://docs.astral.sh/uv/)), in project folder:
```bash
uv sync --group {cuda12,cuda13}       # to have JAX run on GPU, skip if CPU only
uv run python -m ase.run all --regen  # to regenerate estimates (sun-ska can be greatly accelerated with GPU)
uv run python -m ase.plot paper       # to regenerate all numerical plots in the paper
```

# Authors
Yitian Sun, Huangyu Xiao, Jae Hyeok Chang, and Katelin Schutz

# Citation
If you used this code in your work, please cite:
```bibtex
@article{sun2026radio,
    title = "{Radio echoes of axion stars}",
    author = "Sun, Yitian and Xiao, Huangyu and Chang, Jae Hyeok and Schutz, Katelin",
    eprint = "2612.XXXXX",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    month = "12",
    year = "2026"
}
```