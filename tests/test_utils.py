# SPDX-License-Identifier: AGPL-3.0-or-later
import numpy as np

import skel


def test_from_upper(assert_allclose):
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6,6))
    A = 0.5*(A+A.T)
    upper = np.triu(A)

    assert_allclose(skel.utils.from_upper(upper),A)

    polluted = upper + np.tril(rng.normal(size=(6,6)),-1)
    assert_allclose(skel.utils.from_upper(polluted),A)


def test_from_upper_triangle(assert_allclose):
    rng = np.random.default_rng(1)
    A = rng.normal(size=(6,6))
    A = 0.5*(A+A.T)

    assert_allclose(skel.utils.from_upper_triangle(A[skel.utils.UPPER]),A)


def test_fixed_point(assert_allclose):
    x, converged = skel.utils.fixed_point(lambda x: 0.5*x+1.0,np.zeros(1),target=1e-12)

    assert converged
    assert_allclose(x,np.array([2.0]))


def test_fixed_point_not_converged():
    _, converged = skel.utils.fixed_point(lambda x: x+1.0,np.zeros(1),target=1e-12,maxiter=5)

    assert not converged
