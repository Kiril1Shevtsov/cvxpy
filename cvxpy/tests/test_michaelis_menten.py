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

import numpy as np
import pytest

import cvxpy as cp


def test_michaelis_menten_value_curvature_and_gradient():
    x = cp.Variable((2, 2))
    values = np.array([[0.25, 2.0], [4.0, 9.0]])
    x.value = values
    expr = cp.michaelis_menten(x, k=2.0)

    assert expr.shape == values.shape
    assert expr.is_nonneg()
    assert expr.is_concave()
    assert not expr.is_convex()
    assert expr.is_incr(0)
    assert not expr.is_decr(0)
    (domain,) = expr.domain
    assert domain.value()
    np.testing.assert_allclose(expr.value, values / (values + 2))
    analytical = 2 / (values + 2) ** 2
    np.testing.assert_allclose(expr.grad[x].toarray(), np.diag(analytical.ravel(order="F")))

    copied = expr.copy()
    np.testing.assert_allclose(copied.value, expr.value)
    x.value = -values
    assert not domain.value()
    assert expr.grad[x] is None
    assert np.all(np.isneginf(expr.value))


def test_michaelis_menten_at_limits_and_large_scale():
    expr = cp.michaelis_menten([0.0, 1e-12, 1.0, 1e12])
    expected = np.array([0.0, 1e-12 / (1 + 1e-12), 0.5, 1 / (1 + 1e-12)])
    np.testing.assert_allclose(expr.value, expected, rtol=3e-16, atol=0)

    largest = np.finfo(float).max
    assert cp.michaelis_menten(largest, k=largest).value == 0.5


@pytest.mark.parametrize(
    "k", [0, -1, np.nan, np.inf, 1j, np.array([1, 2]), True, np.bool_(True), 10**400]
)
def test_michaelis_menten_rejects_invalid_scale(k):
    with pytest.raises(ValueError, match="positive finite real scalar"):
        cp.michaelis_menten(cp.Variable(), k=k)


@pytest.mark.parametrize("solver", ["CLARABEL", "SCS"])
def test_michaelis_menten_resource_allocation(solver):
    if solver not in cp.installed_solvers():
        pytest.skip(f"{solver} is not installed")
    limits = np.array([0.5, 2.0, 1.25])
    weights = np.array([2.0, 4.0, 5.0])
    budget = cp.Parameter(nonneg=True)
    x = cp.Variable(3)
    utility = sum(weights[i] * cp.michaelis_menten(x[i], limits[i]) for i in range(3))
    prob = cp.Problem(cp.Maximize(utility), [cp.sum(x) <= budget])

    assert prob.is_dcp(dpp=True)
    for total in (5.0, 8.0):
        # At the optimum all x_i are positive. The common marginal value
        # gives x_i + k_i proportional to sqrt(weight_i * k_i).
        expected = (total + limits.sum()) * np.sqrt(weights * limits)
        expected = expected / np.sqrt(weights * limits).sum() - limits
        budget.value = total
        opts = {"eps": 1e-8} if solver == "SCS" else {}
        result = prob.solve(solver=solver, enforce_dpp=True, **opts)
        assert prob.status == cp.OPTIMAL
        np.testing.assert_allclose(x.value, expected, rtol=1.5e-4, atol=1e-6)
        np.testing.assert_allclose(result, weights @ (expected / (expected + limits)), rtol=1e-7)


def test_michaelis_menten_implicit_domain():
    if "CLARABEL" not in cp.installed_solvers():
        pytest.skip("CLARABEL is not installed")
    x = cp.Variable()
    util = cp.michaelis_menten(x, k=2)
    prob = cp.Problem(cp.Maximize(util), [x == -1])
    prob.solve(solver="CLARABEL")
    assert prob.status == cp.INFEASIBLE


def test_michaelis_menten_vector_graph_matches_direct_formula():
    if "CLARABEL" not in cp.installed_solvers():
        pytest.skip("CLARABEL is not installed")
    x = cp.Variable((2, 2))
    values = np.array([[0.7, 0.4], [2.1, 3.0]])
    f = cp.michaelis_menten(x, k=0.5)
    t = cp.Variable((2, 2))
    other = cp.Variable((2, 2))
    g = cp.michaelis_menten(x, k=2)
    prob = cp.Problem(
        cp.Maximize(cp.sum(t + other)), [x == values, t <= f, other <= g]
    )
    prob.solve(solver="CLARABEL")
    assert prob.status == cp.OPTIMAL
    np.testing.assert_allclose(t.value, values / (values + 0.5), atol=1e-8)
    np.testing.assert_allclose(other.value, values / (values + 2), atol=1e-8)
