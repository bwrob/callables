import jax
import jax.numpy as jnp
import numpy as np
from typing import Tuple

def compute_grid_geometry(J: int, sigma_grid: jnp.ndarray, dt_grid: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Computes the spatial nodes and step size for the trinomial tree.
    """
    j_arr = jnp.arange(-J, J + 1)
    dt_base = jnp.mean(dt_grid)
    # dx must satisfy stability: dx = sigma * sqrt(3 * dt)
    dx = jnp.mean(sigma_grid) * jnp.sqrt(3 * dt_base)
    x_nodes = j_arr * dx
    return x_nodes, dx

def get_transition_probabilities(a: float, dt: float, J: int):
    """
    Computes trinomial branching indices (k) and probabilities (p_u, p_m, p_d) 
    for a single time step based on mean reversion speed 'a'.
    """
    j_arr = jnp.arange(-J, J + 1)
    # Expected index after mean reversion
    expected_index = j_arr * jnp.exp(-a * dt)
    # Nearest node index
    k_arr = jnp.clip(jnp.round(expected_index).astype(jnp.int32), -J + 1, J - 1)
    eta = expected_index - k_arr
    
    # Standard Hull-White trinomial probabilities
    p_u = 1/6 + (eta**2 + eta)/2
    p_m = 2/3 - eta**2
    p_d = 1/6 + (eta**2 - eta)/2
    
    return k_arr, p_u, p_m, p_d

def build_transition_matrix(k_arr, p_u, p_m, p_d, M: int, J: int) -> jnp.ndarray:
    """
    Assembles the sparse trinomial branching into a full (M, M) transition matrix.
    """
    row_idx = jnp.arange(M)
    col_m = k_arr + J
    P = jnp.zeros((M, M))
    P = P.at[row_idx, col_m + 1].set(p_u)
    P = P.at[row_idx, col_m].set(p_m)
    P = P.at[row_idx, col_m - 1].set(p_d)
    return P

def calibrate_short_rate_drift(
    Q_curr, dt_i, df_target_next, a_i, sigma_i, x_nodes, J: int
) -> Tuple[jnp.ndarray, float, jnp.ndarray]:
    """
    Performs a single step of Forward Calibration (Arrow-Debreu) 
    to find alpha_i that matches the market discount factor.
    """
    M = 2 * J + 1
    k, pu, pm, pd = get_transition_probabilities(a_i, dt_i, J)
    P = build_transition_matrix(k, pu, pm, pd, M, J)
    
    # Solve for alpha_i: df_target = sum(Q * exp(-(x + alpha) * dt))
    sum_val = jnp.sum(Q_curr * jnp.exp(-x_nodes * dt_i))
    alpha_i = (1.0 / dt_i) * jnp.log(sum_val / df_target_next)
    
    # Update State Prices (Q) for the next time step
    Q_disc = Q_curr * jnp.exp(-(x_nodes + alpha_i) * dt_i)
    Q_next = P.T @ Q_disc
    
    return Q_next, alpha_i, P

def price_portfolio_backward(
    V_next, dt_i, pre_coupon_i, post_coupon_i, call_grids_i, alpha_shocks_i, P_shocks_i, x_nodes, spreads
):
    """
    Performs a single step of Backward Induction for the entire portfolio.
    V_next shape: (N_shocks, N_bonds, M)
    """
    # 1. Rollback: Expectation via Matrix Multiplication
    # Each shock scenario uses its own transition matrix
    V_curr = jax.vmap(lambda v, p: v @ p.T)(V_next, P_shocks_i)
    
    # 2. Discounting: r = x + alpha + spread
    # x_nodes: (M,), alpha: (N_shocks,), spreads: (N_bonds,)
    r_current = x_nodes[None, None, :] + alpha_shocks_i[:, None, None] + spreads[None, :, None]
    V_curr = V_curr * jnp.exp(-r_current * dt_i)
    
    # 3. Path-Dependent Adjustments (Coupons and Callability)
    V_curr = V_curr + pre_coupon_i[None, :, None]
    V_curr = jnp.minimum(V_curr, call_grids_i[None, :, None])
    V_curr = V_curr + post_coupon_i[None, :, None]
    
    return V_curr

def hw_tree_jax_risk_engine(
    a_grid, sigma_grid, scenario_block_sizes, spreads, J, dt_grid, df_target_grids, pre_coupon_grids, post_coupon_grids, call_grids
):
    """
    Massive Time-Dependent Portfolio Risk Engine.
    """
    N_shocks = df_target_grids.shape[0]
    M = 2 * J + 1
    x_nodes, _ = compute_grid_geometry(J, sigma_grid, dt_grid)

    # --- FORWARD PASS: CALIBRATION ---
    def forward_step(Q_curr, step_data):
        dt_i, df_target_next_vec, a_i_vec, sigma_i_vec = step_data 
        
        # Vectorize calibration across all shock scenarios
        step_func = lambda q, df, a, s: calibrate_short_rate_drift(q, dt_i, df, a, s, x_nodes, J)
        Q_next, alpha_i_vec, P_matrices = jax.vmap(step_func)(Q_curr, df_target_next_vec, a_i_vec, sigma_i_vec)
        
        return Q_next, (alpha_i_vec, P_matrices)

    Q_0 = jnp.zeros((N_shocks, M)).at[:, J].set(1.0)
    _, (alpha_grid, P_matrices_grid) = jax.lax.scan(
        forward_step, Q_0, (dt_grid, df_target_grids.T, a_grid, sigma_grid)
    )

    # --- BACKWARD PASS: PRICING ---
    V_N = post_coupon_grids[-1][None, :, None] * jnp.ones((N_shocks, 1, M))
    
    def backward_loop(carry, step_data):
        V_next, step_idx = carry
        dt_i, pre_i, post_i, call_i, alpha_i, P_i = step_data
        
        V_curr = price_portfolio_backward(V_next, dt_i, pre_i, post_i, call_i, alpha_i, P_i, x_nodes, spreads)
        return (V_curr, step_idx + 1), None

    backward_data = (
        dt_grid[::-1],
        pre_coupon_grids[:-1][::-1],
        post_coupon_grids[:-1][::-1],
        call_grids[:-1][::-1],
        alpha_grid[::-1],
        P_matrices_grid[::-1],
    )

    (V_0_array, _), _ = jax.lax.scan(backward_loop, (V_N, 0), backward_data)
    return V_0_array[:, :, J]

def get_jax_risk_engine_jit():
    return jax.jit(hw_tree_jax_risk_engine, static_argnames=["scenario_block_sizes", "J"])
