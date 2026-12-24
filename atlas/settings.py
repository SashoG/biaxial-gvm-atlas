"""Settings of the atlas shared by the scripts in this folder: data sets, wavelength grid, telecom bands.

Import after the bootstrap lines of each script (``code/`` and ``code/atlas/`` on ``sys.path``).
"""
import numpy as np

from t1cat.materials import REGISTRY, PAPER_MAIN, PAPER_ALT

#: main Sellmeier set of each crystal of the paper, and the alternative sets of the atlas (t1cat.materials)
MAIN, ALT = list(PAPER_MAIN), list(PAPER_ALT)

#: alternative atlas sets of each main set (Sellmeier uncertainty of the bands, Sec. 6)
ALT_OF = {"BiBO": ["BiBO (Umemura 2007)"], "RTP": ["RTP (Guillien 2003)"], "KTA": ["KTA (Fenimore 1995)"],
          "RTA": ["RTA (Feve 2000)"], "CTA": ["CTA (Feve 2000)"], "YCOB": ["YCOB (Umemura 2001)"]}

#: alternative sets used for the fixed-cut robustness tables (Tables 4 and S4): ALT_OF plus the Cheng 1994 sets
ROBUSTNESS_ALTS = {"KTP": ["KTP (Cheng 1994)"],
                   "RTP": ["RTP (Guillien 2003)", "RTP (Cheng 1994)"],
                   "CTA": ["CTA (Feve 2000)", "CTA (Cheng 1994)"],
                   "RTA": ["RTA (Feve 2000)"],
                   "KTA": ["KTA (Fenimore 1995)"],
                   "BiBO": ["BiBO (Umemura 2007)"],
                   "YCOB": ["YCOB (Umemura 2001)"]}

#: upper wavelength cap (um) below the Sellmeier limit, where absorption or practice limits the crystal
WAVELENGTH_CAP = {"BiBO": 2.6, "BiBO (Umemura 2007)": 2.6}
#: shortest daughter wavelength of the atlas (um)
SHORTEST_DAUGHTER_UM = 0.5
#: grid step of the published atlas (um)
ATLAS_STEP = 0.01

#: telecom bands (um)
OBAND = (1.260, 1.360)
SBAND = (1.460, 1.530)
CBAND = (1.530, 1.565)
LBAND = (1.565, 1.625)
#: open interval of the "fixed C-band photon" selections: the atlas grid points 1.545 and 1.555 um
CBAND_PICK = (1.544, 1.556)

INTERACTIONS_SHOWN = ("I_fss", "II_fsf")      # (f,f,s) is the mirror image of (f,s,f) and is not shown
CONDITIONS = ("g_s", "g_i", "g_sym")


def wavelength_limits(name):
    """(shortest, longest) daughter wavelength of the atlas for data set ``name`` (um)."""
    mat = REGISTRY[name]
    return max(mat.lmin, SHORTEST_DAUGHTER_UM), min(mat.lmax, WAVELENGTH_CAP.get(name, 9.9))


def wavelength_grid(name, step):
    """Cell-centred daughter-wavelength grid of the atlas (um), rounded to 1e-6 um."""
    lo, hi = wavelength_limits(name)
    return np.round(np.arange(lo + step / 2, hi, step), 6)
