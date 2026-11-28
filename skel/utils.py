# SPDX-License-Identifier: AGPL-3.0-or-later
"""General-purpose numerical utilities."""

import numpy as np


UPPER = np.triu_indices(6)


def logm(a):
    """
    Compute the matrix logarithm of a symmetric matrix.

    The logarithm is evaluated from the eigendecomposition of ``a``, which
    assumes ``a`` to be symmetric. Leading dimensions are broadcast, so a
    stack of matrices with shape ``(...,n,n)`` is supported.

    Parameters
    ----------
    a : numpy.ndarray of shape (...,n,n)
        Symmetric matrix or stack of symmetric matrices.

    Returns
    -------
    numpy.ndarray of shape (...,n,n)
        Matrix logarithm of ``a``.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(a)
    return (eigenvectors*np.log(eigenvalues)[...,None,:])@np.swapaxes(eigenvectors,-1,-2)


def from_upper(A):
    """
    Return a symmetric 6x6 matrix using the upper triangle of A.

    Parameters
    ----------
    A : numpy.ndarray of shape (6,6)
        Matrix whose upper triangle contains the independent entries.

    Returns
    -------
    numpy.ndarray of shape (6,6)
        Symmetric matrix.
    """
    return np.triu(A) + np.triu(A,1).T


def from_upper_triangle(x):
    """
    Assemble a symmetric 6x6 matrix from its upper-triangle entries.

    Parameters
    ----------
    x : numpy.ndarray of shape (21,)
        Upper-triangle entries in row-major order.

    Returns
    -------
    numpy.ndarray of shape (6,6)
        Symmetric matrix.
    """
    A = np.zeros((6,6),dtype=np.result_type(np.asarray(x).dtype,float))
    A[UPPER] = x
    return from_upper(A)


def fixed_point(func,x0,*,target=1e-7,maxiter=500):
    """
    Find a fixed point of ``func`` with Steffensen's method.

    In contrast to :func:`scipy.optimize.fixed_point`, convergence is
    judged on the relative residual ``||func(x) - x||/||func(x)||``
    rather than on the change between successive iterates. The latter
    can stall away from a solution or fail when the iterate is already
    converged and the ``del^2`` acceleration amplifies floating-point
    noise.

    Parameters
    ----------
    func : callable
        Function whose fixed point is sought.
    x0 : numpy.ndarray
        Initial guess.
    target : float, optional
        Target relative residual. Defaults to 1.e-7.
    maxiter : integer, optional
        Maximum number of iterations. Defaults to 500.

    Returns
    -------
    x : numpy.ndarray
        Last iterate.
    converged : bool
        Whether the target residual was reached.

    References
    ----------
    R. L. Burden and J. D. Faires, *Numerical Analysis*, 5th edition,
    PWS-Kent Publishing, 1993, p. 80.
    """
    x = x0
    for _ in range(maxiter):
        f_x = func(x)
        residual = np.linalg.norm(f_x - x)/np.linalg.norm(f_x)
        if residual <= target:
            return x, True

        # Steffensen's method with Aitken's del^2 acceleration.
        f_f_x = func(f_x)
        d = f_f_x - 2.0*f_x + x
        with np.errstate(divide='ignore',invalid='ignore'):
            x = np.where(d != 0, x - (f_x - x)**2/d, f_f_x)
        if not np.all(np.isfinite(x)):
            break
    return x, False
