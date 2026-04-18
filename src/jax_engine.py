import jax
import jax.numpy as jnp
import numpy as np

def hw_tree_jax_portfolio(
    a_scenarios, sigma_scenarios, scenario_block_sizes, J, dt_grid, df_target_grids, pre_coupon_grids, post_coupon_grids, call_grids
):
    N_scenarios = a_scenarios.shape[0]
    N_bonds = pre_coupon_grids.shape[1]
    M = 2 * J + 1
    j_arr = jnp.arange(-J, J + 1)
    dt_base = jnp.mean(dt_grid)
    
    # --- CHALLENGER FIX: INDEPENDENT SPATIAL GRIDS ---
    # dx is now a vector (N_scenarios,)
    dx_scenarios = sigma_scenarios * jnp.sqrt(3 * dt_base)
    # x_arr is now a matrix (N_scenarios, M)
    x_arr_scenarios = j_arr[None, :] * dx_scenarios[:, None]

    scenario_block_sizes_arr = jnp.array(scenario_block_sizes)
    scenario_ends = jnp.cumsum(scenario_block_sizes_arr)
    scenario_starts = scenario_ends - scenario_block_sizes_arr

    # --- FORWARD CALIBRATION (Per Scenario) ---
    def forward_step(Q_curr, step_data):
        dt_i, df_target_next_vec = step_data

        def get_prob_and_alpha(a, sigma, dx, x_arr_bond, df_target_next, Q_bond):
            expected_index = j_arr * jnp.exp(-a * dt_i)
            k_arr = jnp.clip(jnp.round(expected_index).astype(jnp.int32), -J + 1, J - 1)
            eta = expected_index - k_arr
            p_u, p_m, p_d = 1/6+(eta**2+eta)/2, 2/3-eta**2, 1/6+(eta**2-eta)/2
            row_idx = jnp.arange(M)
            col_m = k_arr + J
            P = jnp.zeros((M, M)).at[row_idx, col_m+1].set(p_u).at[row_idx, col_m].set(p_m).at[row_idx, col_m - 1].set(p_d)
            
            # Use bond-specific x_arr
            sum_val = jnp.sum(Q_bond * jnp.exp(-x_arr_bond * dt_i))
            alpha_i = (1.0 / dt_i) * jnp.log(sum_val / df_target_next)
            Q_disc = Q_bond * jnp.exp(-(x_arr_bond + alpha_i) * dt_i)
            Q_next = P.T @ Q_disc
            return Q_next, (alpha_i, P)

        Q_next, (alpha_i_vec, P_matrices) = jax.vmap(get_prob_and_alpha)(
            a_scenarios, sigma_scenarios, dx_scenarios, x_arr_scenarios, df_target_next_vec, Q_curr
        )
        return Q_next, (alpha_i_vec, P_matrices)

    Q_0 = jnp.zeros((N_scenarios, M)).at[:, J].set(1.0)
    _, (alpha_grid, P_matrices_grid) = jax.lax.scan(
        forward_step, Q_0, (dt_grid, df_target_grids.T)
    )

    mapping_indices = jnp.repeat(jnp.arange(N_scenarios), scenario_block_sizes_arr, total_repeat_length=N_bonds)

    # --- BACKWARD PRICING (Block-Vectorized) ---
    V_N = post_coupon_grids[-1][:, None] * jnp.ones((1, M))
    call_grids_rev = call_grids[:-1][::-1]

    def backward_step(carry, step_data):
        V_next, step_idx = carry
        dt_i, pre_i, post_i, alpha_scenarios_i, P_scenarios_i = step_data
        
        V_curr = jnp.zeros_like(V_next)
        for s_idx in range(len(scenario_block_sizes)):
            start = int(np.sum(scenario_block_sizes[:s_idx]))
            size = int(scenario_block_sizes[s_idx])
            V_block = V_next[start : start + size]
            V_curr_block = V_block @ P_scenarios_i[s_idx].T
            
            # Apply discounting using scenario-specific x_arr
            alpha_s = alpha_scenarios_i[s_idx]
            r_s = x_arr_scenarios[s_idx] + alpha_s
            V_curr_block = V_curr_block * jnp.exp(-r_s * dt_i)
            
            V_curr = V_curr.at[start : start + size].set(V_curr_block)

        # Apply bond-specific adjustments
        V_curr = V_curr + pre_i[:, None]
        V_curr = jnp.minimum(V_curr, call_grids_rev[step_idx][:, None])
        V_curr = V_curr + post_i[:, None]
        
        return (V_curr, step_idx + 1), None

    backward_arrays = (
        dt_grid[::-1],
        pre_coupon_grids[:-1][::-1],
        post_coupon_grids[:-1][::-1],
        alpha_grid[::-1],
        P_matrices_grid[::-1],
    )

    (V_0_array, _), _ = jax.lax.scan(backward_step, (V_N, 0), backward_arrays)
    return V_0_array[:, J]

def get_jax_engine_jit():
    return jax.jit(hw_tree_jax_portfolio, static_argnames=["scenario_block_sizes", "J"])
