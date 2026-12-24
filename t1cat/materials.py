"""Material registry: Sellmeier sets and second-order nonlinear tensors of the crystals, with their sources.

Rules followed for every entry:
  * only data read from a primary source (or already verified against it in bibojsa v1.1.0) are entered, and each entry
    names its source (``Sellmeier.source``, ``Material.d_source``) and the date it was checked against the PDF;
  * each Sellmeier set carries the wavelength range stated in its source and is used only inside it
    (``Material.lmin``/``lmax`` = the range common to the three principal indices);
  * d tensors are given in the dielectric frame (x, y, z with n_x < n_y < n_z) in pm/V; ``d=None`` means that no
    verified source is available, and d_eff is then not computed.

``REGISTRY`` maps the registry name (e.g. ``"KTA (Fenimore 1995)"``) to the ``Material``. The tuples at the end of
the module say which data sets the paper uses: ``PAPER_MAIN`` (one main set per crystal), ``PAPER_ALT`` (alternative
sets of the atlas), ``PAPER_ROBUSTNESS_ONLY`` (Tables 4 and S4 only) and ``NOT_IN_PAPER`` (benchmarks only).
"""
from dataclasses import dataclass, replace

import numpy as np

from .sellmeier import Sellmeier

#: contracted (Voigt) index l of d_il -> the index pair (j, k) of d_ijk, 0-based
VOIGT = {1: (0, 0), 2: (1, 1), 3: (2, 2), 4: (1, 2), 5: (0, 2), 6: (0, 1)}


def d_from_voigt(coeffs):
    """Full 3x3x3 tensor d_ijk (symmetric in j, k) from contracted coefficients, e.g. ``dict(d31=2.1, d33=15.4)``.

    Coefficients not given are zero; Kleinman-related elements must be listed explicitly (e.g. d15 and d31).
    """
    d = np.zeros((3, 3, 3))
    for name, value in coeffs.items():
        i, voigt_index = int(name[1]) - 1, int(name[2])
        j, k = VOIGT[voigt_index]
        d[i, j, k] = d[i, k, j] = value
    return d


@dataclass(frozen=True)
class Material:
    """A crystal described by one Sellmeier data set.

    Attributes:
        name:        registry name, e.g. ``"KTP"`` or ``"RTP (Guillien 2003)"``.
        point_group: crystal class ("mm2", "2", "m"); sets which sign variants of a direction differ in d_eff.
        sx, sy, sz:  Sellmeier formulas of n_x, n_y, n_z (dielectric frame, n_x < n_y < n_z).
        d:           3x3x3 tensor d_ijk (pm/V) in the dielectric frame, or None.
        d_source:    source of the d tensor.
        note:        remarks on range, extrapolation or use.
    """
    name: str
    point_group: str
    sx: Sellmeier
    sy: Sellmeier
    sz: Sellmeier
    d: object = None          # 3x3x3 ndarray or None
    d_source: str = ""
    note: str = ""

    @property
    def lmin(self):
        """Shortest wavelength (um) at which all three principal indices are valid."""
        return max(s.lmin for s in (self.sx, self.sy, self.sz))

    @property
    def lmax(self):
        """Longest wavelength (um) at which all three principal indices are valid."""
        return min(s.lmax for s in (self.sx, self.sy, self.sz))

    def nxyz(self, lam):
        """Principal indices (n_x, n_y, n_z) at wavelength(s) ``lam`` (um)."""
        return self.sx.n(lam), self.sy.n(lam), self.sz.n(lam)


# ---------------------------------------------------------------- BiBO (point group 2, 2-fold || x)
_LPR = "Petrov et al., Laser Photonics Rev. 4, 53 (2010), Table 2 (Miyata-Umemura-Kato fit)"
BIBO = Material(
    "BiBO", "2",
    Sellmeier("miyata", (3.0759, 0.03169, 0.03323, 0.01402), 0.32, 3.09, _LPR),
    Sellmeier("miyata", (3.1698, 0.03666, 0.03599, 0.01819), 0.32, 3.09, _LPR),
    Sellmeier("miyata", (3.6546, 0.05116, 0.03713, 0.02299), 0.32, 3.09, _LPR),
    d=d_from_voigt(dict(d11=2.53, d12=3.2, d26=3.2, d13=-1.76, d35=-1.76, d14=1.66, d25=1.66, d36=1.66)),
    d_source="Petrov et al., Laser Photon. Rev. 4, 53 (2010), Kleinman-averaged (as in bibojsa v1.1.0)",
)
_UM = "Umemura, Miyata, Kato, Opt. Mater. 30, 532 (2007), Eq. (1), 0.4740-3.083 um; checked against the PDF 08.12.2026"
BIBO_UMEMURA2007 = Material(
    "BiBO (Umemura 2007)", "2",
    Sellmeier("miyata", (3.07403, 0.03231, 0.03163, 0.013376), 0.474, 3.083, _UM),
    Sellmeier("miyata", (3.16940, 0.03717, 0.03483, 0.01827), 0.474, 3.083, _UM),
    Sellmeier("miyata", (3.6545, 0.05112, 0.03713, 0.02261), 0.474, 3.083, _UM),
    d=BIBO.d, d_source=BIBO.d_source,
)

# Pack, Armstrong, Smith, Appl. Opt. 43, 3319 (2004): relative to KDP d36 = 0.39 pm/V (not an absolute measurement), 1.064 um SHG, same lab for
# KTP, RTP, KTA, RTA. Values from Pack 2004 Table 6 (checked against the PDF 07.12.2026; Kim 2021 Table 1 misprints
# KTP d31 as 2.01, the paper has 2.10). Primary d source for these four; Shoji 1997 (KTP) and Cheng 1994 = cross-checks.
_PACK04 = ("Pack, Armstrong, Smith, Appl. Opt. 43, 3319 (2004), Table 6, 1.064 um SHG; optical frame x=a, y=b, z=c")
_PACK04_D = {
    "KTP": dict(d15=2.02, d31=2.10, d24=3.75, d32=3.75, d33=15.4),
    "RTP": dict(d15=1.98, d31=2.05, d24=3.98, d32=3.82, d33=15.6),
    "RTA": dict(d15=2.17, d31=2.25, d24=3.92, d32=3.89, d33=15.9),
    "KTA": dict(d15=2.30, d31=2.30, d24=3.64, d32=3.66, d33=15.5),
}
D_SHOJI97_KTP = d_from_voigt(dict(d31=2.2, d32=3.7, d33=14.6, d15=1.9, d24=3.7))

# KTP isomorphs: optical frame x=a, y=b, z=c (n_x<n_y<n_z), conventional (de facto) labels, d32>d31.
_CHENG94_D = ("Cheng et al., J. Cryst. Growth 137, 107 (1994), Table 2 (Maker fringes, 1.064 um, +-20%; d33 +-10%); "
              "Kleinman d15=d31, d24=d32. Same lab/method for all isomorphs; KTP there d33=16.9 vs Shoji 14.6 -> scale ~ +15%.")
_xc = " Cross-check sets: Shoji 1997 (KTP, D_SHOJI97_KTP) and Cheng 1994 Table 2 (all isomorphs, +-20%)."
_PACK_SRC = {k: _PACK04 + "." + _xc for k in ("KTP", "RTP", "RTA")}
_PACK_SRC["KTA"] = _PACK04 + "; d15, d24 partly Kleinman-inferred." + _xc

# ---------------------------------------------------------------- KTP (mm2)
_KT = "Kato & Takaoka, Appl. Opt. 41, 5040 (2002); form A+B/(l^2-C)+D/(l^2-E) (refractiveindex.info 'formula 4', C3=0)"
KTP = Material(
    "KTP", "mm2",
    Sellmeier("kato2pole", (3.29100, 0.04140, 0.03978, 9.35522, 31.45571), 0.43, 3.54, _KT),
    Sellmeier("kato2pole", (3.45018, 0.04341, 0.04597, 16.98825, 39.43799), 0.43, 3.54, _KT),
    Sellmeier("kato2pole", (4.59423, 0.06206, 0.04763, 110.80672, 86.12171), 0.43, 3.54, _KT),
    d=d_from_voigt(_PACK04_D["KTP"]), d_source=_PACK_SRC["KTP"],
    note="Sellmeier checked against the Kato & Takaoka 2002 PDF (Eq. 1), 07.12.2026: identical.",
)

# ---------------------------------------------------------------- RTP (mm2)
_MOK = "Mikami, Okamoto, Kato, Opt. Mater. 31, 1628 (2009), Eq. (1), read from the PDF 07.12.2026"
RTP = Material(
    "RTP", "mm2",
    Sellmeier("kato2pole", (4.65575, 0.04068, 0.04750, 204.2586, 130.7684), 0.5321, 3.1842, _MOK),
    Sellmeier("kato2pole", (4.76892, 0.04490, 0.05130, 221.3309, 134.2832), 0.5321, 3.1842, _MOK),
    Sellmeier("kato2pole", (7.97109, 0.06079, 0.05968, 1234.6913, 269.8094), 0.5321, 3.1842, _MOK),
    d=d_from_voigt(_PACK04_D["RTP"]), d_source=_PACK_SRC["RTP"],
)

# ---------------------------------------------------------------- KTA (mm2)
_FEN = "Fenimore, Schepler, Ramabadran, McPherson, JOSA B 12, 794 (1995), Eq. (2), undoped KTA, read from the PDF 07.12.2026"
KTA_FENIMORE1995 = Material(
    "KTA (Fenimore 1995)", "mm2",
    Sellmeier("cheng", (1.90713, 1.23522, 0.19692, 0.01025), 0.40, 3.5, _FEN),
    Sellmeier("cheng", (2.15912, 1.00099, 0.21844, 0.01096), 0.40, 3.5, _FEN),
    Sellmeier("cheng", (2.14786, 1.29559, 0.22719, 0.01436), 0.40, 3.5, _FEN),
    d=d_from_voigt(_PACK04_D["KTA"]), d_source=_PACK_SRC["KTA"],
    note="Alternative KTA set. Indices measured 0.41-3.6 um; used here to 3.5 um (fit residuals, Fig. 2). Indices depend on Fe/In impurity (Kato 1994).",
)
_K94 = "Kato, IEEE J. Quantum Electron. 30, 881 (1994), KTA Sellmeier, read from the PDF 07.12.2026 (range not stated)"
KTA_KATO1994 = Material(
    "KTA (Kato 1994)", "mm2",
    Sellmeier("miyata", (3.1533, 0.04029, 0.04932, 0.01320), 0.50, 3.5, _K94),
    Sellmeier("miyata", (3.1775, 0.04353, 0.05640, 0.01444), 0.50, 3.5, _K94),
    Sellmeier("miyata", (3.4487, 0.06334, 0.05887, 0.01646), 0.50, 3.5, _K94),
    d=d_from_voigt(_PACK04_D["KTA"]), d_source=_PACK_SRC["KTA"],
    note="Used only in bench03 (SHG check), not in the atlas; lmin/lmax are placeholders (range not stated in the paper).",
)

# ---------------------------------------------------------------- RTA (mm2)
_K03 = "Kato, Takaoka, Umemura, Jpn. J. Appl. Phys. 42, 6420 (2003) RTA, Eq. (2.1), 0.459-3.129 um, read from the PDF 07.12.2026"
RTA = Material(
    "RTA", "mm2",
    Sellmeier("miyata", (3.21992, 0.04763, 0.04063, 0.01035), 0.459, 3.129, _K03),
    Sellmeier("miyata", (3.24185, 0.05056, 0.04532, 0.01062), 0.459, 3.129, _K03),
    Sellmeier("kato2pole", (7.00229, 0.06787, 0.05241, 917.9906, 261.3629), 0.459, 3.129, _K03),
    d=d_from_voigt(_PACK04_D["RTA"]), d_source=_PACK_SRC["RTA"],
)

# ---------------------------------------------------------------- CTA (mm2)
_M11 = "Mikami, Okamoto, Kato, J. Appl. Phys. (2011) CTA, 0.5321-3.183 um, read from the PDF 07.12.2026"
CTA = Material(
    "CTA", "mm2",
    Sellmeier("fradkin", (1.91529, 1.47442, 0.03636, 3.34240, 256.3489, 0.0), 0.5321, 3.183, _M11),
    Sellmeier("fradkin", (2.17626, 1.25709, 0.04516, 3.57582, 268.5551, 0.0), 0.5321, 3.183, _M11),
    Sellmeier("fradkin", (2.46519, 1.16730, 0.06049, 3.69079, 278.8889, 0.0), 0.5321, 3.183, _M11),
    d=d_from_voigt(dict(d31=2.1, d32=3.4, d33=18.1, d15=2.1, d24=3.4)),
    d_source=_CHENG94_D + " CTA also in Cheng et al., APL 63, 2618 (1993).",
)

# ---------------------------------------------------------------- LBO (mm2, polar axis c = optical y)
# Optical frame x=a, y=c, z=b. Literature (de facto) crystal-frame values d31=-0.67, d32=0.85, d33=0.04 pm/V
# (Roberts 1992 Table VI lists them as IEEE d31=0.85, d32=-0.67 and notes the literature reversal).
# Mapping crystal (a,b,c)->optical (x,z,y): d31->d21, d32->d23, d33->d22, d15->d16, d24->d34 (Kleinman d15=d31, d24=d32).
# Check: xy-plane type I SHG gives d_eff = d32 cos(phi) (standard result).
_K94L = "Kato, IEEE J. Quantum Electron. 30, 2950 (1994), improved Sellmeier, read from the PDF 07.12.2026"
LBO = Material(
    "LBO", "mm2",
    Sellmeier("kato_poly", (2.4542, 0.01125, 0.01135, 0.01388, 0.0, 0.0), 0.27, 2.5, _K94L),
    Sellmeier("kato_poly", (2.5390, 0.01277, 0.01189, 0.01849, 4.3025e-5, 2.9131e-5), 0.27, 2.5, _K94L),
    Sellmeier("kato_poly", (2.5865, 0.01310, 0.01223, 0.01862, 4.5778e-5, 3.2526e-5), 0.27, 2.5, _K94L),
    d=d_from_voigt(dict(d21=-0.67, d16=-0.67, d23=0.85, d34=0.85, d22=0.04)),
    d_source="Roberts, IEEE JQE 28, 2057 (1992), Table VI (literature labels d31=-0.67, d32=0.85, d33=0.04), "
             "Kleinman; transformed to the optical frame x=a, y=c, z=b.",
    note="Validity range ~0.27-2.5 um is a working assumption (flag); IR terms fitted to OPO data up to ~2.5 um.",
)

# ---------------------------------------------------------------- Feve 2000 arsenates and Guillien 2003 RTP
# Read from the PDFs 07.12.2026; every axis checked against the tabulated resonances lambda_UV=C^(1/p), lambda_IR=E^(1/q)
# and the n_z(1.064) anchors (KTA 1.8679, RTA 1.8808, CTA 1.9204). These are the sets used by Kim et al. 2021.
_FEV = "Feve et al., JOSA B 17, 775 (2000), Table 1; n_x,n_y 0.4-5.3 um, n_z 0.4-3.6 um (KTA, RTA), 0.4-2.1 um (CTA)"
def _fev(A, B, C, D, E, p, q, lmax):
    """Feve 2000 set with the coefficients in the order of the paper's Table 1 (A, B, C, D, E, p, q)."""
    return Sellmeier("feve", (A, B, C, p, D, E, q), 0.4, lmax, _FEV)
KTA_FEVE = Material(
    "KTA (Feve 2000)", "mm2",
    _fev(2.1495, 1.0203, 0.042378, 0.5531, 72.3045, 1.9951, 1.9567, 5.3),
    _fev(2.1308, 1.0564, 0.042523, 0.6927, 54.8505, 2.0017, 1.7261, 5.3),
    _fev(2.1931, 1.2382, 0.059171, 0.5088, 53.2898, 1.8920, 2.0000, 3.6),
    d=d_from_voigt(_PACK04_D["KTA"]), d_source=_PACK_SRC["KTA"],
)
RTA_FEVE = Material(
    "RTA (Feve 2000)", "mm2",
    _fev(2.3162, 0.9187, 0.047651, 9.6192, 841.2982, 1.9965, 2.0020, 5.3),
    _fev(2.4674, 0.7906, 0.057959, 2.1021, 211.900, 1.9936, 1.9764, 5.3),
    _fev(2.5902, 0.8983, 0.072667, 0.7528, 68.6252, 1.9851, 2.0099, 3.6),
    d=d_from_voigt(_PACK04_D["RTA"]), d_source=_PACK_SRC["RTA"],
)
CTA_FEVE = Material(
    "CTA (Feve 2000)", "mm2",
    _fev(2.0408, 1.2924, 0.047575, 1.9304, 156.5049, 2.0008, 1.9874, 5.3),
    _fev(2.4330, 0.9591, 0.068339, 4.2292, 305.9224, 1.9853, 1.9338, 5.3),
    _fev(2.5723, 1.0532, 0.080077, 0.6178, 40.7806, 2.0297, 1.9934, 2.1),
    d=CTA.d, d_source=CTA.d_source,
    note="n_z valid only to 2.1 um: degenerate EPM pairs (~2.06 um) sit at the edge.",
)
_GUI = "Guillien et al., Opt. Mater. 22, 155 (2003), Table 3; n_x 0.50-4.22, n_y 0.56-4.24, n_z 0.94-3.40 um"
RTP_GUILLIEN = Material(
    "RTP (Guillien 2003)", "mm2",
    Sellmeier("guillien", (2.1982, 0.89948, 0.21520, 1.5433, 11.585, 1.9727, 1.9505), 0.50, 4.22, _GUI),
    Sellmeier("guillien", (2.2804, 0.84585, 0.22963, 1.1009, 9.6602, 1.9696, 1.9369), 0.56, 4.24, _GUI),
    Sellmeier("guillien", (2.3412, 1.0609, 0.26461, 0.97140, 8.1490, 2.0585, 2.0038), 0.94, 3.40, _GUI),
    d=d_from_voigt(_PACK04_D["RTP"]), d_source=_PACK_SRC["RTP"],
    note="n_z fitted only from 0.94 um: pumps below that rely on extrapolation of n_z.",
)

# ---------------------------------------------------------------- YCOB (point group m, mirror normal to y || b)
# d tensors: Pack et al., JOSA B 22, 417 (2005), Tables 3-4 ("This paper"), 1.064 um, optical frame x,y,z
# (n_x<n_y<n_z, y || b). Voigt: d11=dxxx, d12=dxyy, d26=dyyx, d13=dxzz, d35=dzxz, d15=dxxz, d31=dzxx,
# d24=dyyz, d32=dzyy, d33=dzzz. Sign of x (a- vs c-octant) as in Pack; phi must span 0-180 deg.
_PACK05 = "Pack et al., JOSA B 22, 417 (2005), Tables 3-4, 1.064 um SHG, optical frame with y || b"
_SEG = "Segonds et al., Opt. Mater. 29, 975 (2007), Table 1; checked: NCPM along z at 0.836/3.046 um, SHG 1064 xz 30.8 deg"
YCOB = Material(
    "YCOB", "m",
    Sellmeier("segonds", (2.6629, 0.034508, 0.0009115, 0.010944, 0.000016415), 0.40, 3.05, _SEG),
    Sellmeier("segonds", (2.846, 0.038086, 0.00098163, 0.020364, 0.00010088), 0.40, 3.05, _SEG),
    Sellmeier("segonds", (2.9027, 0.0423, 0.00068559, 0.020262, 0.00029925), 0.40, 3.05, _SEG),
    d=d_from_voigt(dict(d11=0.155, d12=0.235, d26=0.24, d13=-0.59, d35=-0.59, d15=-0.30, d31=-0.30,
                        d24=1.62, d32=1.62, d33=-1.20)),
    d_source=_PACK05,
    note="Aka indices quoted by Pack 2005 differ (n_x(1064) 1.6669 vs 1.6376 here).",
)
# Umemura et al., JJAP 40, 596 (2001) (YCOB, eq. 1), form A + B/(l^2-C) - D l^2. Probable set of Jin 2020.
# Coefficients checked against the original PDF on 08.12.2026: identical to Liu et al., Opt. Express 25, 11867 (2017) Table 2.
# Stated validity: 0.3547-1.9079 um (used so, lmax 1.908).
_UM01 = "Umemura et al., JJAP 40, 596 (2001), eq. (1); stated range 0.355-1.908 um"
YCOB_UMEMURA2001 = Material(
    "YCOB (Umemura 2001)", "m",
    Sellmeier("miyata", (2.7697, 0.02034, 0.01779, 0.00643), 0.355, 1.908, _UM01),
    Sellmeier("miyata", (2.8741, 0.02213, 0.01871, 0.01078), 0.355, 1.908, _UM01),
    Sellmeier("miyata", (2.9107, 0.02232, 0.01887, 0.01256), 0.355, 1.908, _UM01),
    d=YCOB.d, d_source=YCOB.d_source,
)


# ---------------------------------------------------------------- Cheng 1994 isomorph Sellmeiers (third set, robustness only)
# Cheng, Cheng, Galperin, Morris Hotsenpiller, Bierlein, J. Cryst. Growth 137, 107 (1994), Table 3,
# n^2 = A + B/(1-(C/l)^2) - D l^2, prism data 0.458-1.5 um; read from the PDF 08.12.2026 (KTP row reproduces
# n_x(1.064)=1.7399, n_z(1.064)=1.8296). Beyond 1.5 um the indices are extrapolated -> flag.
_C94 = "Cheng et al., J. Cryst. Growth 137, 107 (1994), Table 3; prism data 0.458-1.5 um"
def _c94(A, B, C, D):
    """Cheng 1994 Table 3 row; range 0.458-1.5 um (prism data)."""
    return Sellmeier("cheng", (A, B, C, D), 0.458, 1.5, _C94)
KTP_CHENG1994 = Material("KTP (Cheng 1994)", "mm2",
    _c94(2.11460, 0.89188, 0.20861, 0.01320), _c94(2.15180, 0.87862, 0.21801, 0.01327),
    _c94(2.31360, 1.00012, 0.23831, 0.01679), d=KTP.d, d_source=KTP.d_source,
    note="lmax 1.5 um is the measured range; used up to ~3 um only as an extrapolated robustness check.")
RTP_CHENG1994 = Material("RTP (Cheng 1994)", "mm2",
    _c94(2.15559, 0.93307, 0.20994, 0.01452), _c94(2.38494, 0.73603, 0.23891, 0.01583),
    _c94(2.27723, 1.11030, 0.23454, 0.01995), d=RTP.d, d_source=RTP.d_source,
    note="lmax 1.5 um is the measured range; extrapolated beyond.")
CTA_CHENG1994 = Material("CTA (Cheng 1994)", "mm2",
    _c94(2.34498, 1.04863, 0.22044, 0.01483), _c94(2.74440, 0.70733, 0.26033, 0.01526),
    _c94(2.53666, 1.10600, 0.24988, 0.01711), d=CTA.d, d_source=CTA.d_source,
    note="lmax 1.5 um is the measured range; extrapolated beyond.")

# ---- main KTA set = Feve 2000 (most recent full-range set, passes the SHG check);
# Fenimore 1995 becomes an alternative; Kato 1994 (range not stated) is kept only for bench03, not in the atlas.
KTA = replace(KTA_FEVE, name="KTA", note="Main KTA set (Feve 2000).")

REGISTRY = {m.name: m for m in (BIBO, BIBO_UMEMURA2007, KTP, RTP, RTP_GUILLIEN, KTA, KTA_FEVE, KTA_FENIMORE1995, KTA_KATO1994,
                                 RTA, RTA_FEVE, CTA, CTA_FEVE, LBO, YCOB,
                                 YCOB_UMEMURA2001,
                                 KTP_CHENG1994, RTP_CHENG1994, CTA_CHENG1994)}

# Data sets of the paper (atlas and robustness tables) and sets kept only for benchmarks.
# This release contains atlas results only for PAPER_MAIN + PAPER_ALT.
PAPER_MAIN = ("BiBO", "KTP", "RTP", "KTA", "RTA", "CTA", "LBO", "YCOB")
PAPER_ALT = ("BiBO (Umemura 2007)", "RTP (Guillien 2003)", "KTA (Fenimore 1995)",
             "RTA (Feve 2000)", "CTA (Feve 2000)", "YCOB (Umemura 2001)")
PAPER_ROBUSTNESS_ONLY = ("KTP (Cheng 1994)", "RTP (Cheng 1994)", "CTA (Cheng 1994)")
NOT_IN_PAPER = ("KTA (Kato 1994)", "KTA (Feve 2000)")  # duplicates/benchmarks only
if set(PAPER_MAIN + PAPER_ALT + PAPER_ROBUSTNESS_ONLY + NOT_IN_PAPER) != set(REGISTRY):     # every set classified once
    raise RuntimeError("t1cat.materials: the paper lists (PAPER_*, NOT_IN_PAPER) do not match REGISTRY")
