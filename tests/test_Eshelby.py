# SPDX-License-Identifier: AGPL-3.0-or-later
import itertools

import numpy as np
import pytest
from scipy import special

import skel


# Reference implementation of the Eshelby tensor as a full 4th-order tensor


def _reference_N_D(K):
    """Calculate N/D from the acoustic tensor K."""
    e = np.zeros((3, 3, 3))
    e[0, 1, 2] = e[1, 2, 0] = e[2, 0, 1] = +1.0                                                     # Levi-Civita symbol
    e[0, 2, 1] = e[2, 1, 0] = e[1, 0, 2] = -1.0

    N = 0.5*np.einsum('ikl,jmn,...km,...ln',e,e,K,K)
    D = np.sum(N[...,0:1,:]*K[...,0:1,:],axis=-1,keepdims=True)

    return N/D


def reference_G(C,xi):
    """
    Calculate the G tensor for a stiffness in matrix notation.

    Parameters
    ----------
    C : numpy.ndarray, shape (3,3,3,3)
        Stiffness
    xi : np.ndarray of shape (:,:,3)
    """
    # https://doi.org/10.1007/BF00370053, eq (3)
    K = np.einsum('ijkl,...j,...l',C,xi,xi)
    return np.einsum('...k,...l,...ij',xi,xi,_reference_N_D(K))


def reference_eshelby(C,*,a,N_zeta3,N_omega):
    """
    Calculate the Eshelby tensor for a stiffness in matrix notation.

    Parameters
    ----------
    C : numpy.ndarray, shape (3,3,3,3)
        Stiffness
    a : sequence of int, len (3)
        Axis length
    N_zeta3 : integer
        Number of integration points
    N_omega : integer
        Number of integration points

    References
    ----------
    Gavazzi, A.C., Lagoudas, D.C.
    On the numerical evaluation of Eshelby's tensor and its application to elastoplastic fibrous composites.
    Computational Mechanics 7, 13–19 (1990).
    https://doi.org/10.1007/BF00370053
    """
    xi, w = skel.Eshelby._quadrature(a,N_zeta3,N_omega)
    G = reference_G(C,xi)
    return np.sum(np.einsum('mnkl,...imjn,...',C,G,w)
                 +np.einsum('mnkl,...jmin,...',C,G,w),axis=(0,1))/(8*np.pi)                         # eq. (4)


def eshelby_isotropic_sphere(nu):
    """Eshelby tensor for sphere in an isotropic medium."""
    # http://micro.stanford.edu/~caiwei/me340b/content/me340b-lecture02-v03.pdf
    # https://www.brown.edu/Departments/Engineering/Courses/EN224/eshelby/eshelby.html
    d = lambda i,j: 1 if i==j else 0
    S = np.zeros((3,3,3,3))
    for i,j,k,l in itertools.product(*[range(3)]*4):
        S[i,j,k,l] = (5*nu-1)/(15*(1-nu))*d(i,j)*d(k,l) \
                   + (4-5*nu)/(15*(1-nu))*(d(i,k)*d(j,l) + d(i,l)*d(j,k))
    return S


def triclinic_material():
    """Random stable triclinic stiffness in Voigt notation."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6,6))
    C = A@A.T + 6.*np.eye(6)
    C = (C+C.T)*.5
    material = {'crystal_system':'triclinic'}
    for i in range(6):
        for j in range(i,6):
            material[f'C_{i+1}{j+1}'] = C[i,j]
    return material


MATERIALS = [
    ('cubic',{'crystal_system':'cubic',
              'C_11':124.1e9,'C_12':93.7e9,'C_44':46.4e9},[1.0,1.0,1.0]),
    ('hexagonal',{'crystal_system':'hexagonal',
                  'C_11':59.5e9,'C_12':25.6e9,'C_44':16.5e9,'C_33':61.7e9,'C_13':21.5e9},[1.0,1.4,2.7]),
    ('trigonal',{'crystal_system':'trigonal',
                 'C_11':270.0e9,'C_12':100.0e9,'C_13':90.0e9,'C_33':280.0e9,'C_44':80.0e9,
                 'C_14':15.0e9,'C_15':-8.0e9},[2.0,1.0,1.3]),
    ('orthorhombic',{'crystal_system':'orthorhombic',
                     'C_11':283.0e9,'C_12':154.4e9,'C_13':126.2e9,'C_22':273.6e9,'C_23':126.8e9,
                     'C_33':279.8e9,'C_44':72.4e9,'C_55':47.3e9,'C_66':92.0e9},[1.1,1.4,3.0]),
    ('triclinic',triclinic_material(),[1.1,1.6,2.4]),
]


def test_isotropic_sphere(assert_allclose):
    C_11 = 124.1e9
    C_12 = 93.7e9
    nu = C_12/(C_11+C_12)
    C = skel.Voigt.to_3x3x3x3_stiffness(skel.Hooke.C('isotropic',C_11=C_11,C_12=C_12))
    S_iso = eshelby_isotropic_sphere(nu)
    assert_allclose(S_iso,reference_eshelby(C,a=[1,1,1],N_zeta3=3,N_omega=100))


def test_S_isotropic_sphere(assert_allclose):
    C_11 = 124.1e9
    C_12 = 93.7e9
    nu = C_12/(C_11+C_12)
    C = skel.Voigt.to_3x3x3x3_stiffness(skel.Hooke.C('isotropic',C_11=C_11,C_12=C_12))
    C_Mandel = skel.Mandel.to_6x6_stiffness(C)
    S_iso = eshelby_isotropic_sphere(nu)
    assert_allclose(skel.Eshelby.S(C_Mandel,a=[1,1,1],N_zeta3=3,N_omega=100),
                    skel.Mandel.to_6x6(S_iso))


@pytest.mark.parametrize('material,a',[m[1:] for m in MATERIALS],ids=[m[0] for m in MATERIALS])
def test_S(material,a,assert_allclose):
    C = skel.Voigt.to_3x3x3x3_stiffness(skel.Hooke.C(**material))
    C_Mandel = skel.Mandel.to_6x6_stiffness(C)

    xi, w = skel.Eshelby._quadrature(a,4,8)
    S_ref = reference_eshelby(C,a=a,N_zeta3=4,N_omega=8)
    S = skel.Eshelby.S(C_Mandel,xi=xi,w=w)

    assert_allclose(S,skel.Mandel.to_6x6(S_ref))
    assert_allclose(S,skel.Eshelby.S(C_Mandel,a=a,N_zeta3=4,N_omega=8))


def test_S_invalid_input():
    C = skel.Mandel.to_6x6_stiffness(
        skel.Voigt.to_3x3x3x3_stiffness(
            skel.Hooke.C('cubic',C_11=124.1e9,C_12=93.7e9,C_44=46.4e9)))
    xi, w = skel.Eshelby._quadrature([1,1,1],4,8)
    invalid = [
        ({},'provide either'),
        ({'xi':xi},'provide either'),
        ({'w':w},'provide either'),
        ({'a':[1,1,1]},'provide either'),
        ({'a':[1,1,1],'N_zeta3':4},'provide either'),
        ({'a':[1,1,1],'N_zeta3':4,'N_omega':8,'xi':xi},'provide either'),
        ({'a':[1,1],'N_zeta3':4,'N_omega':8},'length 3'),
        ({'xi':xi[...,:2],'w':w},'shape'),
        ({'xi':xi,'w':w[:-1]},'shape'),
        ({'xi':np.stack([xi,xi]),'w':np.stack([w,w])},'shape'),
    ]
    for kwargs,message in invalid:
        with pytest.raises(ValueError,match=message):
            skel.Eshelby.S(C,**kwargs)


def test_quadrature_vectorization(assert_allclose):
    n_zeta3 = n_omega = 24
    a = 1.1
    b = 1.5
    c = 3.2
    zeta3s, ws_zeta3 = special.roots_legendre(n_zeta3)
    omegas, ws_omega = (_*np.pi for _ in special.roots_legendre(n_omega))
    omegas+=np.pi

    xis, ws = skel.Eshelby._quadrature([a,b,c],n_zeta3,n_omega)
    assert_allclose(ws,np.outer(ws_zeta3,ws_omega))
    for i,(zeta3,w_zeta3) in enumerate(zip(zeta3s,ws_zeta3)):
        for j,(omega,w_omega) in enumerate(zip(omegas,ws_omega)):
            xi = np.array([(1-zeta3**2)**.5*np.cos(omega)/a,
                           (1-zeta3**2)**.5*np.sin(omega)/b,
                           zeta3/c])
            assert_allclose(xi,xis[i,j])

def test_G_vectorization(assert_allclose):
    C_11 = 124.1e9
    C_12 = 93.7e9
    C_44 = 46.4e9
    C66 = skel.Hooke.C('cubic',C_11=C_11,C_12=C_12,C_44=C_44)
    C = skel.Voigt.to_3x3x3x3_stiffness(C66)
    n_zeta3 = n_omega = 40
    a = 1.1
    b = 1.4
    c = 3.0
    xis, w = skel.Eshelby._quadrature([a,b,c],n_zeta3,n_omega)
    Gs = reference_G(C,xis)
    for i in range(n_zeta3):
        for j in range(n_omega):
            assert_allclose(reference_G(C,xis[i,j]),Gs[i,j])
