from astropy.time import Time
import numpy as np
import rebound
from .ephemeris import compute_sky_observables, get_observer_state_ecliptic

def propagate(matched_df, epochs, location):
    if matched_df.empty:
        return {}
    t_comp = Time(epochs[0]).tt 
    t_start = Time(epochs[1]).tt 
    t_end = Time(epochs[2]).tt 
    unique_epochs = []
    for ep in [t_comp, t_start, t_end]:
        if not any(abs((ep-p).to_value("s"))<1e-5 for p in unique_epochs):
            unique_epochs.append(ep)
    unique_epochs.sort(key=lambda ep: float(ep.mjd))

    obs_states = {ep.mjd: get_observer_state_ecliptic(ep, location) for ep in unique_epochs}

    t0_mjd = float(matched_df["epoch_mjd_tdt"].iloc[0])
    sim = rebound.Simulation()
    sim.units = ("AU", "yr", "Msun")
    sim.integrator = "ias15"
    t0_iso = Time(t0_mjd, format="mjd", scale = "tt").utc.iso
    planets = ["Sun", "Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
    sim.add(planets, date=t0_iso, plane="ecliptic")
    sim.move_to_hel()

    cov_cols = [f"cov_cart_{i}{j}" for i in range(1,7) for j in range(i,7)]
    iu = np.triu_indices(6)
    designations = list(matched_df.index)
    ast_indices = []
    var_groups = []
    cov0_dict = {}
    for desig, row in matched_df.iterrows():
        sim.add(m=0.0, x= row["x"], y=row["y"], z=row["z"], vx=row["vx"], vy=row["vy"], vz=row["vz"])
        p_idx = sim.N -1
        ast_indices.append(p_idx)
        P0 = np.zeros((6,6))
        P0[iu] = row[cov_cols].to_numpy(dtype=float)
        P0 = P0 + P0.T - np.diag(np.diag(P0))
        cov0_dict[desig]=P0
        v_list = []
        for coord in ["x", "y", "z", "vx", "vy", "vz"]:
            var = sim.add_variation(testparticle=p_idx)
            setattr(var.particles[p_idx], coord, 1.0)
            v_list.append(var)
        var_groups.append(v_list)

        snapshots = {desig: {} for desig in designations}
        for ep in unique_epochs:
            dt_yr = (ep.mjd -t0_mjd)/365.25
            sim.integrate(dt_yr)
            r_obs, v_obs = obs_states[ep.mjd]

            is_start = abs((ep - t_start).to_value("s"))<1e-5
            for k, desig in enumerate(designations):
                p = sim.particles[ast_indices[k]]
                r_ast = np.array([p.x, p.y, p.z])
                v_ast = np.array([p.vx, p.vy, p.vz])
                P_t = None
                if is_start:
                    Phi = np.zeros((6,6))
                    for j, var in enumerate(var_groups[k]):
                        vp = var.particles[ast_indices[k]]
                        Phi[:,j] = [vp.x, vp.y, vp.z, vp.vx, vp.vy, vp.vz]
                    P_t = Phi @ cov0_dict[desig] @ Phi.T
                    snapshots[desig][ep.mjd] = compute_sky_observables(r_ast, v_ast, P_t, r_obs, v_obs, compute_ellipse=is_start)
            def _snap_for(desig, target_ep):
                best_mjd = min(snapshots[desig].keys(), key=lambda m: abs(m-target_ep.mjd))
                return snapshots[desig][best_mjd]

            final_results = {}
            for desig in designations:
                comp_s = _snap_for(desig, t_comp)
                start_s = _snap_for(desig, t_start)
                end_s = _snap_for(desig, t_end)

                final_results[desig] = {
                    "H": float(matched_df.loc[desig, "H"]),
                    "SMAA_3sigma": start_s["smaa_3sigma"],
                    "SMIA_3sigma": start_s["smia_3sigma"],
                    "THETA_3sigma": start_s["theta_3sigma"],
                    "LOV_PA": start_s["lov_pa"],
                    "data_arc_days": None,
                    "RA": start_s["ra"],
                    "DEC": start_s["dec"],
                    "RA_end": end_s["ra"],
                    "DEC_end": end_s["dec"],
                    "RA_cosdec_rate": start_s["ra_cosdec_rate"],
                    "DEC_rate": start_s["dec_rate"],
                    "sky_speed": start_s["sky_speed"],
                    "RA_horizons": comp_s["ra"],
                    "DEC_horizons": comp_s["dec"],
                    "RA_cosdec_rate_horizons": comp_s["ra_cosdec_rate"],
                    "DEC_rate_horizons": comp_s["dec_rate"],
                    "sky_speed_horizons": comp_s["sky_speed"],
                }
            return final_results



