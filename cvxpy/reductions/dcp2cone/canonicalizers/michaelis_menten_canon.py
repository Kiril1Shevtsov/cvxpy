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

import numpy as np

from cvxpy.expressions.constants import Constant
from cvxpy.expressions.variable import Variable
from cvxpy.utilities.power_tools import gm
from cvxpy.utilities.solver_context import SolverInfo


def michaelis_menten_canon(expr, args, solver_context: SolverInfo | None = None):
    x = args[0]
    t = Variable(expr.shape)
    sqrt_k = Constant(np.full(expr.shape, math.sqrt(expr.k)))
    # t <= x/(x+k) iff k <= (x+k)*(1-t) for x >= 0.
    return t, [gm(sqrt_k, x + expr.k, 1 - t), x >= 0]
