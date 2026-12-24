"""Sellmeier (dispersion) formulas. Wavelength ``lam`` in micrometres; every formula returns n^2.

The functional forms are named after the paper that introduced them, so that the coefficients can be entered
exactly as printed in the source, without rearranging them (which is where transcription errors happen):

  ==========  =====================================================  ==============================================
  form        n^2(l)                                                 used for
  ==========  =====================================================  ==============================================
  miyata      A + B/(l^2 - C) - D l^2                                BiBO (LPR 2010 Table 2), RTA n_x/n_y, KTA Kato
  kato2pole   A + B/(l^2 - C) + D/(l^2 - E)                          KTP (Kato & Takaoka 2002), RTP (Mikami 2009)
  fradkin     A + B1 l^2/(l^2 - C1) + B2 l^2/(l^2 - C2) - D l^2      CTA (Mikami 2011, with D = 0)
  cheng       A + B/(1 - (C/l)^2) - D l^2                            KTP isomorphs (Cheng 1994), KTA (Fenimore 1995)
  kato_poly   A + B/(l^2 - C) - D l^2 + E l^4 - F l^6                LBO (Kato 1994; E = F = 0 for n_x)
  feve        A + B l^p/(l^p - C) + D l^q/(l^q - E)                  Feve et al., JOSA B 17, 775 (2000), Eq. 3
  guillien    A + B/(1 - (C/l)^p) + D/(1 - (E/l)^q)                  Guillien et al., Opt. Mater. 22, 155 (2003)
  segonds     A + B/l^2 + C/l^4 - D l^2 - E l^4                      Segonds et al., Opt. Mater. 29, 975 (2007)
  ==========  =====================================================  ==============================================

The order of the coefficients in ``Sellmeier.coeffs`` is the order of the unpacking in each function below.
"""
from dataclasses import dataclass

import numpy as np


# Each function takes l2 = lambda^2 (um^2) and the coefficient tuple, and returns n^2.
def _miyata(l2, coeffs):
    A, B, C, D = coeffs
    return A + B / (l2 - C) - D * l2


def _kato2pole(l2, coeffs):
    A, B, C, D, E = coeffs
    return A + B / (l2 - C) + D / (l2 - E)


def _fradkin(l2, coeffs):
    A, B1, C1, B2, C2, D = coeffs
    return A + B1 * l2 / (l2 - C1) + B2 * l2 / (l2 - C2) - D * l2


def _cheng(l2, coeffs):
    A, B, C, D = coeffs
    return A + B / (1.0 - C * C / l2) - D * l2


def _kato_poly(l2, coeffs):
    A, B, C, D, E, F = coeffs
    return A + B / (l2 - C) - D * l2 + E * l2 ** 2 - F * l2 ** 3


def _feve(l2, coeffs):
    A, B, C, p, D, E, q = coeffs
    lam = np.sqrt(l2)
    return A + B * lam ** p / (lam ** p - C) + D * lam ** q / (lam ** q - E)


def _guillien(l2, coeffs):
    A, B, C, D, E, p, q = coeffs
    lam = np.sqrt(l2)
    return A + B / (1.0 - (C / lam) ** p) + D / (1.0 - (E / lam) ** q)


def _segonds(l2, coeffs):
    A, B, C, D, E = coeffs
    return A + B / l2 + C / l2 ** 2 - D * l2 - E * l2 ** 2


#: form name -> (n^2 function, number of coefficients)
FORMS = {
    "miyata": (_miyata, 4),
    "kato2pole": (_kato2pole, 5),
    "fradkin": (_fradkin, 6),
    "cheng": (_cheng, 4),
    "kato_poly": (_kato_poly, 6),
    "feve": (_feve, 7),
    "guillien": (_guillien, 7),
    "segonds": (_segonds, 5),
}


@dataclass(frozen=True)
class Sellmeier:
    """One principal refractive index n(lambda) of a crystal.

    Attributes:
        form:   name of the functional form, a key of ``FORMS``.
        coeffs: coefficients in the order of the form (see the module docstring).
        lmin, lmax: range of validity stated in the source (um). The code never evaluates a set outside it,
                except where a script says so explicitly (extrapolation flags).
        source: bibliographic source of the coefficients and of the range.
    """
    form: str
    coeffs: tuple
    lmin: float
    lmax: float
    source: str = ""

    def __post_init__(self):
        if self.form not in FORMS:
            raise ValueError(f"unknown Sellmeier form {self.form!r}; known forms: {', '.join(FORMS)}")
        n_expected = FORMS[self.form][1]
        if len(self.coeffs) != n_expected:
            raise ValueError(f"Sellmeier form {self.form!r} needs {n_expected} coefficients, got {len(self.coeffs)}")

    def n2(self, lam):
        """n^2 at wavelength(s) ``lam`` (um); scalar or array."""
        l2 = np.asarray(lam, dtype=float) ** 2
        formula, _ = FORMS[self.form]
        return formula(l2, self.coeffs)

    def n(self, lam):
        """Refractive index at wavelength(s) ``lam`` (um); scalar or array."""
        return np.sqrt(self.n2(lam))
