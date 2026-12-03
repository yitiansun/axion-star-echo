import numpy as np
from scipy import interpolate


def loglog_interp(x, y):
    """Linear interpolation of log y in log x; returns a function x_new -> y_new."""
    raw_interp = interpolate.interp1d(np.log(x), np.log(y), kind="linear", bounds_error=True)
    return lambda x_new: np.exp(raw_interp(np.log(x_new)))

def save_npy(file, data):
    """np.save, creating the parent folder if needed."""
    file.parent.mkdir(parents=True, exist_ok=True)
    np.save(file, data)
    print(f"wrote {file}")

def load_npy(file):
    """Load a dict saved with save_npy."""
    return np.load(file, allow_pickle=True).item()
