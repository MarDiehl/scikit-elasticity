# SPDX-License-Identifier: AGPL-3.0-or-later
r"""
Transformation of symmetric tensors between matrix and compressed notation.

All conventions store the unique elements of a symmetric tensor as a vector
of length 6 (2nd order) or as a 6x6 matrix (4th order). The available
conventions are:

``Mandel``
    Convention attributed to J. Mandel, using a single weight for stress
    and strain.
``Voigt``
    Convention attributed to W. Voigt, using different weights for stress
    and strain.
``natural``
    Natural basis that separates hydrostatic and deviatoric contributions.
"""

from . import Mandel
from . import Voigt
from . import natural
