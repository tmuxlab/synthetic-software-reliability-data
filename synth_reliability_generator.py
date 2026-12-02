# synth_reliability_generator.py
import os, json, zipfile
from datetime import datetime
import numpy as np
import pandas as pd

def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)

def negbinomial_rng(rng, mu, k):
    """Negative binomial via Gamma-Poisson mixture.
    mean=mu, var=mu+mu^2/k. k->inf => Poisson.
    """
    mu = np.maximum(mu, 1e-9)
    if k is None or k <= 0:
        return rng.poisson(mu)
    lam = rng.gamma(shape=k, scale=mu / k)
    return rng.poisson(lam)

def make_release_schedule(T, kind="short", seed=0):
    rng = np.random.default_rng(seed)
    days = []
    d = rng.integers(14, 22) if kind == "short" else rng.integers(21, 31)
    while d <= T:
        days.append(int(d))
        step = int(rng.integers(21, 29)) if kind == "short" else int(rng.integers(30, 46))
        d += step
    return set(days)

def generate_dataset(name, T, profile, seed=0):
    rng = np.random.default_rng(seed)

    kind = "short" if T <= 120 else "long"
    release_days = make_release_schedule(T, kind=kind, seed=seed + 999)
    release_flag = np.array([1 if (t+1) in release_days else 0 for t in range(T)], dtype=int)

    # day index
    t = np.arange(1, T + 1)
    weekday = (t - 1) % 7
    weekday_factor = np.where(weekday < 5, 1.0, 0.55)

    # ---- test_effort ----
    base_effort   = profile.get("base_effort", 7.0)
    effort_trend  = profile.get("effort_trend", 0.005)
    effort_noise  = profile.get("effort_noise", 0.6)
    release_ramp  = profile.get("release_ramp", 1.2)

    ramp = np.zeros(T)
    for i in range(T):
        if release_flag[i] == 1:
            for j, mult in zip([0, -1, -2], [release_ramp, release_ramp * 0.9, release_ramp * 0.8]):
                idx = i + j
                if 0 <= idx < T:
                    ramp[idx] += mult

    test_effort = (base_effort * weekday_factor * (1 + effort_trend * (t - 1))
                   + ramp + rng.normal(0, effort_noise, T))
    test_effort = np.clip(test_effort, 0.5, None)

    # ---- environment ----
    env_level      = profile.get("env_level", 0.55)
    env_week_amp   = profile.get("env_week_amp", 0.10)
    env_noise      = profile.get("env_noise", 0.08)
    env_spike_prob = profile.get("env_spike_prob", 0.04 if T > 120 else 0.03)
    env_spike_amp  = profile.get("env_spike_amp", 0.25)
    release_env_bump = profile.get("release_env_bump", 0.08)

    environment = env_level + env_week_amp * np.sin(2*np.pi*(t/7.0)) + rng.normal(0, env_noise, T)
    spikes = (rng.random(T) < env_spike_prob).astype(float)
    environment = environment + spikes * env_spike_amp + release_flag * release_env_bump
    environment = np.clip(environment, 0.0, 1.0)

    # ---- coverage ----
    cov0     = profile.get("cov0", 0.15)
    cov_max  = profile.get("cov_max", 0.92 if T > 120 else 0.85)
    cov_rate = profile.get("cov_rate", 0.018 if T <= 120 else 0.010)
    dip      = profile.get("release_cov_dip", 0.02)

    coverage = np.zeros(T)
    coverage[0] = cov0
    for i in range(1, T):
        gain = cov_rate * (test_effort[i] / base_effort) * (1 - coverage[i-1] / cov_max)
        coverage[i] = coverage[i-1] + gain + rng.normal(0, 0.002)
        if release_flag[i] == 1:
            coverage[i] = max(0.05, coverage[i] - dip)
        coverage[i] = np.clip(coverage[i], 0.0, cov_max)

    # ---- state + other vars ----
    base_changes = profile.get("base_changes", 3.0 if T <= 120 else 4.5)
    change_noise = profile.get("change_noise", 1.8)
    release_change_bump = profile.get("release_change_bump", 5.0)

    sev_high0 = profile.get("sev_high0", 0.55)
    sev_low   = profile.get("sev_low", 0.20)
    sev_decay = profile.get("sev_decay", 0.012 if T <= 120 else 0.006)
    release_sev_bump = profile.get("release_sev_bump", 0.10)

    open_bugs = np.zeros(T, dtype=int)
    open_bugs[0] = int(profile.get("open_bugs0", 18 if T <= 120 else 30))

    changes = np.zeros(T, dtype=int)
    severity_mix = np.zeros(T)

    software_faults = np.zeros(T, dtype=int)
    cumulative_faults = np.zeros(T, dtype=int)

    # GO-like increment base
    a = profile.get("a", 220 if T <= 120 else 900)
    b = profile.get("b", 0.035 if T <= 120 else 0.012)

    # delayed effect of changes
    lag = profile.get("change_lag", 2)

    # dispersion (k small => strong overdispersion)
    k = profile.get("negbin_k", None)

    # intensity coefficients
    w_eff  = profile.get("w_eff", 0.14)
    w_env  = profile.get("w_env", 0.55)
    w_chg  = profile.get("w_chg", 0.09)
    w_open = profile.get("w_open", 0.02)
    w_cov  = profile.get("w_cov", -2.2)
    w_rel  = profile.get("w_rel", 0.55)
    base_log = profile.get("base_log", 0.5)
    tail = profile.get("tail", 0.0)
    inject_coef = profile.get("inject_coef", 0.0)
    scale = profile.get("scale", 1.0)
    mu_cap = profile.get("mu_cap", 50.0)

    # open_bugs closure params
    close_base = profile.get("close_base", 0.35)
    close_eff_coef = profile.get("close_eff_coef", 0.06)
    track_frac = profile.get("track_frac", 0.7)
    release_backlog_bump = profile.get("release_backlog_bump", 6)
    chg_backlog_coef = profile.get("chg_backlog_coef", 0.05)
    change_burst_prob = profile.get("change_burst_prob", 0.05 if T > 120 else 0.04)
    change_burst_amp  = profile.get("change_burst_amp", 6.0)

    changes_float = np.zeros(T)

    for i in range(T):
        # severity_mix
        severity_mix[i] = (sev_low + (sev_high0 - sev_low) * np.exp(-sev_decay * i)
                           + release_flag[i] * release_sev_bump + rng.normal(0, 0.03))
        severity_mix[i] = float(np.clip(severity_mix[i], 0.05, 0.95))

        # changes
        backlog = open_bugs[i-1] if i > 0 else open_bugs[0]
        mean_changes = (base_changes + chg_backlog_coef * backlog
                        + release_flag[i] * release_change_bump
                        + rng.normal(0, change_noise))
        if rng.random() < change_burst_prob:
            mean_changes += change_burst_amp
        changes[i] = int(np.clip(round(max(0, mean_changes)), 0, 60))
        changes_float[i] = changes[i]

        # GO increment
        m_t = a * (1 - np.exp(-b * (i + 1)))
        m_prev = a * (1 - np.exp(-b * i))
        go_inc = max(1e-6, m_t - m_prev)

        chg_lagged = changes_float[i-lag] if i - lag >= 0 else changes_float[0]

        # intensity mean
        log_mu = (base_log
                  + w_eff * np.log1p(test_effort[i])
                  + w_env * (environment[i] - 0.5)
                  + w_chg * np.log1p(chg_lagged)
                  + w_open * np.log1p(backlog)
                  + w_cov * coverage[i]
                  + w_rel * release_flag[i])

        if tail > 0:
            log_mu += tail * (1 - np.exp(-0.01 * i))

        mu = float(softplus(log_mu) * scale * go_inc)

        # injection from changes
        mu += float(inject_coef * chg_lagged * severity_mix[i])

        mu = float(np.clip(mu, 0.0, mu_cap))
        y = int(negbinomial_rng(rng, mu, k))

        software_faults[i] = y
        cumulative_faults[i] = (cumulative_faults[i-1] + y) if i > 0 else y

        # update open_bugs (state)
        close_rate = close_base + close_eff_coef * np.log1p(test_effort[i])
        close_rate *= (1 - 0.4 * severity_mix[i])
        prev_open = open_bugs[i] if i == 0 else open_bugs[i]
        closed = int(np.clip(round(close_rate * prev_open), 0, 9999))
        new_tracked = int(round(track_frac * y))

        if i < T - 1:
            open_bugs[i+1] = max(0, prev_open + new_tracked - closed)
            if release_flag[i] == 1:
                open_bugs[i+1] += int(release_backlog_bump)

    df = pd.DataFrame({
        "day": t.astype(int),
        "test_effort": np.round(test_effort, 2),
        "coverage": np.round(coverage, 3),
        "changes": changes.astype(int),
        "open_bugs": open_bugs.astype(int),
        "severity_mix": np.round(severity_mix, 3),
        "environment": np.round(environment, 3),
        "release_flag": release_flag.astype(int),
        "software_faults": software_faults.astype(int),
        "cumulative_faults": cumulative_faults.astype(int),
    })

    meta = {
        "name": name,
        "days": int(T),
        "seed": int(seed),
        "release_days": sorted(list(release_days)),
        "profile": profile,
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    return df, meta

def main(out_dir="synth_reliability_out"):
    os.makedirs(out_dir, exist_ok=True)

    profiles = {
        # ---- Short (21d) ----
        "S1_simple_growth": dict(a=100, b=0.12, negbin_k=30, base_log=0.4, w_eff=0.15, w_env=0.45, w_cov=-2.0, w_rel=0.5, inject_coef=0.0),
        "S2_overdispersed": dict(a=140, b=0.10,negbin_k=6, base_log=0.6, env_spike_prob=0.06,env_spike_amp=0.30, env_noise=0.10, w_env=0.65,w_cov=-2.3, inject_coef=0.05),
        "S3_release_shift": dict(a=120,
    b=0.10,
    negbin_k=10,
    release_ramp=2.0,
    release_env_bump=0.15,
    release_change_bump=9.0,
    release_sev_bump=0.18,
    release_backlog_bump=12,
    w_rel=0.8,
    inject_coef=0.2),

        # ---- Long (90d) ----
        "L1_tailing_growth": dict(a=260,
    b=0.030,
    tail=0.4,
    negbin_k=100,
    w_cov=-2.4,
    base_log=0.35),
        "L2_change_injection": dict(a=300,
    b=0.028,
    base_changes=5.5,
    release_change_bump=9.0,
    change_burst_prob=0.08,
    change_burst_amp=9.0,
    inject_coef=0.25,
    negbin_k=7,
    w_chg=0.12),
        "L3_env_seasonal": dict(a=280,
    b=0.032,
    env_week_amp=0.18,
    env_noise=0.12,
    env_spike_prob=0.06,
    env_spike_amp=0.35,
    w_env=0.75,
    negbin_k=15),
    }

    paths = []
    for i, (name, prof) in enumerate(profiles.items()):
        T = 21 if name.startswith("S") else 90
        df, meta = generate_dataset(name, T, prof, seed=1000 + i * 17)
        csv_path = os.path.join(out_dir, f"{name}.csv")
        meta_path = os.path.join(out_dir, f"{name}.meta.json")
        df.to_csv(csv_path, index=False)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        paths += [csv_path, meta_path]

    readme_path = os.path.join(out_dir, "README.txt")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("Synthetic software reliability datasets (7 vars + targets). See *.meta.json for parameters.\n")
    paths.append(readme_path)

    zip_path = os.path.join(out_dir, "synth_reliability_6sets.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, arcname=os.path.basename(p))

    print("Saved:", zip_path)

if __name__ == "__main__":
    main()
