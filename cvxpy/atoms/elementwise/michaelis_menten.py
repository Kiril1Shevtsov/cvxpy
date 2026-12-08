"""
Copyright, the CVXPY authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import math
from numbers import Real

import numpy as np

from cvxpy.atoms.elementwise.elementwise import Elementwise
from cvxpy.constraints.constraint import Constraint


class michaelis_menten(Elementwise):
    r"""Elementwise concave saturation :math:`x/(x+k)` on :math:`x\geq 0`.

    Parameters
    ----------
    x : Expression or array_like
        Real argument. The atom imposes the nonnegative domain.
    k : float, optional
        Positive finite constant at which the function reaches one half.
        Must be a numeric scalar, not a CVXPY expression.
    """

    def __init__(self, x, k: float = 1.0) -> None:
        error = "k must be a positive finite real scalar"
        if not isinstance(k, Real) or isinstance(k, (bool, np.bool_)):
            raise ValueError(error)
        try:
            self.k = float(k)
        except OverflowError as exc:
            raise ValueError(error) from exc
        if not 0 < self.k < math.inf:
            raise ValueError(error)
        super().__init__(x)

    @Elementwise.numpy_numeric
    def numeric(self, values):
        x = values[0]
        nonnegative = np.maximum(x, 0)
        # Divide by the larger of x and k before adding, to avoid overflow.
        ratio = np.minimum(nonnegative, self.k) / np.maximum(nonnegative, self.k)
        numerator = np.where(nonnegative <= self.k, ratio, 1.0)
        return np.where(x >= 0, numerator / (1.0 + ratio), -np.inf)

    def sign_from_args(self) -> tuple[bool, bool]:
        return (True, False)

    def is_atom_convex(self) -> bool:
        return False

    def is_atom_concave(self) -> bool:
        return True

    def is_incr(self, idx) -> bool:
        return True

    def is_decr(self, idx) -> bool:
        return False

    def get_data(self) -> list[float]:
        return [self.k]

    def _grad(self, values):
        x = values[0]
        if np.any(x < 0):
            return [None]
        scale = np.maximum(x, self.k)
        scaled_k = self.k / scale
        grad = (scaled_k / (scaled_k + x / scale) ** 2) / scale
        return [self.elemwise_grad_to_diag(grad, self.args[0].size, self.size)]

    def _domain(self) -> list[Constraint]:
        return [self.args[0] >= 0]
