# SPDX-License-Identifier: AGPL-3.0-or-later
r"""
Numerical evaluation of the Eshelby tensor for ellipsoidal inclusions.

The Eshelby tensor :math:`\mathbb{S}` relates the eigenstrain
:math:`\varepsilon^*` of an ellipsoidal inclusion to the constrained
strain :math:`\varepsilon^c = \mathbb{S} : \varepsilon^*` in an
infinite matrix.
"""

import numpy as np
from scipy import special

from .transformations import Mandel


def _quadrature(a,N_zeta3,N_omega):
    """
    Gauss-Legendre quadrature over the surface of the ellipsoid.

    Parameters
    ----------
    a : sequence of float, len (3)
        Axis lengths.
    N_zeta3 : integer
        Number of Gauss-Legendre integration points in zeta3.
    N_omega : integer
        Number of Gauss-Legendre integration points in omega.

    Returns
    -------
    xi : numpy.ndarray of shape (N_zeta3,N_omega,3)
        Integration directions on the ellipsoid surface, scaled by the
        inverse axis lengths.
    w : numpy.ndarray of shape (N_zeta3,N_omega)
        Tensor-product Gauss-Legendre weights, including the factor pi
        from the mapping of omega.

    References
    ----------
    A. C. Gavazzi and D. C. Lagoudas, Computational Mechanics 7:13-19, 1990, eq. (3)
    https://doi.org/10.1007/BF00370053
    """
    zeta3, w_zeta3 = special.roots_legendre(N_zeta3)
    omega, w_omega = (_*np.pi for _ in special.roots_legendre(N_omega))
    omega+=np.pi
    p = np.meshgrid(zeta3,omega,indexing='ij')
    w = np.prod(np.stack(np.meshgrid(w_zeta3,w_omega,indexing='ij'),axis=-1),axis=-1)
    xi = np.stack([(1-p[0]**2)**.5*np.cos(p[1])/a[0],
                   (1-p[0]**2)**.5*np.sin(p[1])/a[1],
                   p[0]/a[2]],axis=-1)
    return xi, w


def S(C,*,
      a=None,N_zeta3=None,N_omega=None,
      xi=None,w=None):
    r"""
    Calculate the Eshelby tensor numerically.

    Parameters
    ----------
    C : numpy.ndarray, shape (6,6)
        Stiffness of the reference medium in Mandel notation.
    a : sequence of float, len (3), optional
        Axis lengths of the ellipsoidal inclusion.
    N_zeta3 : integer, optional
        Number of Gauss-Legendre integration points in zeta3.
    N_omega : integer, optional
        Number of Gauss-Legendre integration points in omega.
    xi : numpy.ndarray of shape (N_zeta3,N_omega,3), optional
        Precomputed integration directions.
    w : numpy.ndarray of shape (N_zeta3,N_omega), optional
        Precomputed quadrature weights.

    Returns
    -------
    S : numpy.ndarray, shape (6,6)
        Eshelby tensor in Mandel notation.

    Raises
    ------
    ValueError
        If not exactly one of (a, N_zeta3, N_omega) or (xi, w) is
        provided, or if the provided shapes are inconsistent.

    Notes
    -----
    The Eshelby tensor :math:`\mathbb{S}` maps the eigenstrain
    :math:`\varepsilon^*` to the constrained strain
    :math:`\varepsilon^c = \mathbb{S} : \varepsilon^*`.

    Provide either ``a``, ``N_zeta3``, and ``N_omega`` or the
    precomputed ``xi`` and ``w``.

    References
    ----------
    A. C. Gavazzi and D. C. Lagoudas, Computational Mechanics 7:13-19, 1990
    https://doi.org/10.1007/BF00370053
    """
    error = 'provide either "a", "N_zeta3", and "N_omega" or "xi" and "w"'
    computed = (a is not None,N_zeta3 is not None,N_omega is not None)
    given = (xi is not None,w is not None)
    if all(computed):
        if any(given):
            raise ValueError(error)
        if len(a) != 3:
            raise ValueError('"a" must have length 3')
        xi, w = _quadrature(a,N_zeta3,N_omega)
    elif all(given):
        if any(computed):
            raise ValueError(error)
        if xi.ndim != 3 or w.ndim != 2 or xi.shape[-1] != 3 or xi.shape[:-1] != w.shape:
            raise ValueError('"xi" must have shape (N_zeta3,N_omega,3) and "w" shape (N_zeta3,N_omega)')
    else:
        raise ValueError(error)

    # Contract the Mandel basis tensors with xi: v[A,i] = B_A[i,j] xi_j.
    v = np.tensordot(xi,Mandel.BASIS,axes=([-1],[2]))

    K = v.swapaxes(-1,-2) @ (C @ v)                   # Acoustic tensor K = v^T C v
    ND = np.linalg.inv(0.5*(K+K.swapaxes(-1,-2)))     # N/D = K^-1 for the symmetric acoustic tensor

    # Symmetrized outer products sym(xi (x) ND[p,:]) for each row p of ND.
    T = 0.5*(xi[...,None,:,None]*ND[...,:,None,:]+xi[...,None,None,:]*ND[...,:,:,None])

    u = np.tensordot(T,Mandel.BASIS,axes=([-2,-1],[1,2]))     # Project onto the Mandel basis
    Q = u @ C.T                                               # Q = C u

    # Blocks S_ij with the second index pair (k,l) in Mandel notation.
    S_ = xi[..., :,None,None]*Q[...,None,:,:]+xi[...,None,:,None]*Q[...,:,None,:]

    # Compress the first index pair (i,j).
    S_ = np.swapaxes(np.tensordot(S_,Mandel.BASIS,axes=([-3,-2],[1,2])),-1,-2)

    return np.sum(w[...,None,None]*S_,axis=(0,1))/(8*np.pi)                                         # eq. (4)
