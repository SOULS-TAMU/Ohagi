"""Schur elimination for caller-supplied simultaneous Newton/KKT blocks."""

from time import perf_counter

import numpy as np
from scipy.linalg import lu_factor, lu_solve, solve


def schur_batched(shared, rhs, local, coupling, local_rhs, *, timing=None):
    """Solve a homogeneous batch of arrowhead KKT blocks without Python pivots.

    All local blocks must have the same dimensions and be nonsingular. The
    leading axis indexes independent blocks. Use ``schur_step`` for ragged
    blocks. Timing, when supplied, has the same contract as ``schur_step``.
    """
    begin = perf_counter() if timing is not None else 0.0
    columns = np.concatenate((np.asarray(local_rhs)[..., None], coupling), axis=-1)
    solved = np.linalg.solve(local, columns)
    particular, inverse_coupling = solved[..., 0], solved[..., 1:]
    reduced = shared - np.einsum("nki,nkj->ij", coupling, inverse_coupling)
    residual = rhs - np.einsum("nki,nk->i", coupling, particular)
    local_done = perf_counter() if timing is not None else 0.0
    shared_step = np.linalg.solve(reduced, residual)
    shared_done = perf_counter() if timing is not None else 0.0
    increments = particular - inverse_coupling @ shared_step
    if timing is not None:
        timing(
            local_done - begin, shared_done - local_done, perf_counter() - shared_done
        )
    return shared_step, increments


def schur_step(shared, rhs, blocks, *, timing=None):
    """Solve an arrowhead system with dense sample-local pivots.

    Each block is (local matrix, coupling to shared variables, local RHS).
    Blocks must be nonsingular. The caller owns assembly and equivalence to
    the reduced objective, including any projection optimality conditions.
    If supplied, timing receives local elimination, shared solve, and local
    recovery wall times in seconds, in that order.
    """
    reduced = np.array(shared, dtype=float, copy=True)
    residual = np.array(rhs, dtype=float, copy=True)
    solved = []
    begin = perf_counter() if timing is not None else 0.0
    for local, coupling, local_rhs in blocks:
        factor = lu_factor(local)
        inverse_coupling = lu_solve(factor, coupling)
        inverse_rhs = lu_solve(factor, local_rhs)
        reduced -= coupling.T @ inverse_coupling
        residual -= coupling.T @ inverse_rhs
        solved.append((inverse_coupling, inverse_rhs))
    local_done = perf_counter() if timing is not None else 0.0
    shared_step = solve(reduced, residual)
    shared_done = perf_counter() if timing is not None else 0.0
    increments = tuple(b - a @ shared_step for a, b in solved)
    if timing is not None:
        timing(
            local_done - begin, shared_done - local_done, perf_counter() - shared_done
        )
    return shared_step, increments
