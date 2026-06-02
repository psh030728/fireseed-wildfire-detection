# -*- coding: utf-8 -*-
"""
Fireseed Plume (FiPy) Live Simulator — Complete, Feedback-Integrated

Features
- 2D advection–diffusion with stable upwind convection & adaptive dt (CFL)
- Positivity enforcement after each step
- Divergence-free stochastic "forest" wind or CSV time-series wind
- Gaussian sources with robust coord→cell indexing & cut-off stencil
- ~2,500 m²-per-node sensor grid, optional first-order sensor lag (tau)
- Live plotting (optional), snapshots, detection-time map & summary
- CLI via argparse; results & snapshots saved to an output folder

Dependencies
- numpy, matplotlib, FiPy 3.x (pip install fipy numpy matplotlib)

CSV wind formats supported:
1) time_s,u,v
2) time_s,speed,dir_from_deg   (meteorological FROM direction; CW from North)
"""

import os, math, csv, time, argparse, pathlib, sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from fipy import Grid2D, CellVariable, FaceVariable, TransientTerm, DiffusionTerm

# ---------- Utils ----------
def str2bool(x: str) -> bool:
    return str(x).lower() in ("1", "true", "t", "y", "yes", "on")

def ensure_dir(p: str) -> str:
    path = pathlib.Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return str(path)

def pretty_bytes(n: int) -> str:
    units = ['B','KB','MB','GB','TB']
    i = 0
    f = float(n)
    while f >= 1024 and i < len(units)-1:
        i += 1
        f /= 1024
    return f"{f:.1f}{units[i]}"

# ---------- CLI ----------
def get_args():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # Domain & numerics
    ap.add_argument("--Lx", type=float, default=1000.0, help="Domain length x [m]")
    ap.add_argument("--Ly", type=float, default=1000.0, help="Domain length y [m]")
    ap.add_argument("--Nx", type=int,   default=200,    help="Cells in x")
    ap.add_argument("--Ny", type=int,   default=200,    help="Cells in y")
    ap.add_argument("--D",  type=float, default=5.0,    help="Diffusivity [m^2/s]")
    ap.add_argument("--T_end", type=float, default=900.0, help="End time [s]")
    ap.add_argument("--safety", type=float, default=0.35, help="CFL safety factor (0< s <=1)")

    # Wind
    ap.add_argument("--wind", choices=["forest", "csv"], default="forest", help="Wind source")
    ap.add_argument("--U_mean", type=float, nargs=2, default=(2.0, 0.0), help="Base wind (u,v) [m/s]")
    ap.add_argument("--forest_intensity", type=float, default=0.20, help="I = sigma/|U| RMS intensity")
    ap.add_argument("--forest_corr", type=float, nargs=2, default=(75.0, 75.0), help="Corr length (Lx,Ly) [m]")
    ap.add_argument("--forest_tau", type=float, default=60.0, help="Temporal scale [s]")
    ap.add_argument("--forest_modes", type=int, default=12, help="Fourier modes")
    ap.add_argument("--forest_seed", type=int, default=42, help="Seed for RNG")

    ap.add_argument("--csv", type=str, default="wind_timeseries.csv", help="CSV file path for wind")
    ap.add_argument("--csv_has_uv", type=str2bool, default=False, help="If true: time,u,v. Else: time,speed,dir_from_deg")

    # Sources
    ap.add_argument(
        "--source",
        action="append",
        default=None,
        help=("Gaussian source as 'x,y,q,t_on,t_off,sigma'. "
              "Can repeat multiple times. sigma=0 injects to single cell.")
    )
    ap.add_argument("--default_source", type=str, default="120,500,5,0,inf,10",
                    help="Used when --source omitted. 'inf' allowed for t_off.")
    ap.add_argument("--gauss_cutoff", type=float, default=3.0, help="Gaussian radius = cutoff*sigma")

    # Sensors
    ap.add_argument("--sensor_area", type=float, default=2500.0, help="≈ area per node [m²]")
    ap.add_argument("--C_thresh", type=float, default=1e-4, help="Detection threshold (arb. units)")
    ap.add_argument("--sensor_tau", type=float, default=5.0, help="Sensor low-pass tau [s]; 0 = disabled")

    # Plotting / saving
    ap.add_argument("--live", type=str2bool, default=True, help="Live plotting on/off")
    ap.add_argument("--plot_log", type=str2bool, default=True, help="Log color scale for concentration")
    ap.add_argument("--cmin", type=float, default=1e-7, help="Log scale vmin")
    ap.add_argument("--cmax", type=float, default=1e-3, help="Log scale vmax")
    ap.add_argument("--clinmax", type=float, default=None, help="Linear scale vmax (auto if None)")
    ap.add_argument("--vis_dt", type=float, default=10.0, help="Visualization interval [sim s]")
    ap.add_argument("--print_dt", type=float, default=20.0, help="Logging interval [sim s]")
    ap.add_argument("--snap", type=float, nargs="*", default=[300.0, 600.0], help="Snapshot times [s]")
    ap.add_argument("--save_snap_png", type=str2bool, default=False, help="Save snapshot PNG")
    ap.add_argument("--draw_sensors", type=str2bool, default=False, help="Draw sensor markers")
    ap.add_argument("--outdir", type=str, default="out_plume", help="Output folder (created if missing)")

    # Early-stop
    ap.add_argument("--mass_eps", type=float, default=1e-6, help="Total mass early-stop epsilon")
    ap.add_argument("--stop_after_adv_frac", type=float, default=0.6, help="min advective crossing fraction to allow mass stop")

    return ap.parse_args()


# ---------- Core helpers ----------
def safe_dt(U_bound, dx, dy, D, safety=0.35):
    cand = []
    if U_bound > 1e-12:
        cand.append(min(dx, dy) / U_bound)
    dt_adv  = min(cand) if cand else float('inf')
    dt_diff = 0.25 * min(dx*dx, dy*dy) / max(D, 1e-12)
    return max(1e-9, safety * min(dt_adv, dt_diff))

def parse_source_str(s: str):
    # "x,y,q,t_on,t_off,sigma" ; allow "inf"
    parts = s.split(",")
    if len(parts) != 6:
        raise ValueError(f"Bad --source '{s}' (expect 6 comma-separated fields)")
    x, y, q, t0, t1, sig = parts
    x = float(x); y = float(y); q = float(q)
    t0 = float(t0)
    t1 = math.inf if t1.strip().lower() in ("inf","infinity") else float(t1)
    sig = float(sig)
    return (x, y, q, t0, t1, sig)

def build_sources(args):
    src_list = []
    if args.source:
        for s in args.source:
            src_list.append(parse_source_str(s))
    else:
        src_list.append(parse_source_str(args.default_source))
    return src_list

# Robust coord→nearest cell index (independent of FiPy internal ordering)
def nearest_cell_index(xp, yp, Xc, Yc):
    return int(np.argmin((Xc - xp)**2 + (Yc - yp)**2))

def gaussian_stencil(x0, y0, sigma, cutoff, dx, dy, Nx, Ny, Xc, Yc):
    if sigma <= 0.0:
        return [(nearest_cell_index(x0, y0, Xc, Yc), 1.0)]
    rmax = cutoff * sigma
    ix_min = max(0, int((x0 - rmax) // dx)); ix_max = min(Nx - 1, int((x0 + rmax) // dx))
    iy_min = max(0, int((y0 - rmax) // dy)); iy_max = min(Ny - 1, int((y0 + rmax) // dy))
    pairs, wsum = [], 0.0
    for ix in range(ix_min, ix_max + 1):
        xc = (ix + 0.5) * dx
        for iy in range(iy_min, iy_max + 1):
            yc = (iy + 0.5) * dy
            r2 = (xc - x0)**2 + (yc - y0)**2
            if r2 <= rmax * rmax:
                w = math.exp(-0.5 * r2 / (sigma * sigma))
                idx = nearest_cell_index(xc, yc, Xc, Yc)
                pairs.append((idx, w)); wsum += w
    if wsum == 0.0:
        return [(nearest_cell_index(x0, y0, Xc, Yc), 1.0)]
    return [(i, w/wsum) for (i, w) in pairs]

def make_regular_grid_positions(L, target_area):
    pitch = math.sqrt(max(1e-9, target_area))
    n = max(1, int(round(L / pitch)))
    spacing = L / n
    start = spacing / 2.0
    coords = np.array([start + i * spacing for i in range(n)], dtype=float)
    return n, spacing, coords

# ---------- Main ----------
def main():
    args = get_args()
    outdir = ensure_dir(args.outdir)

    # Headless safe: if live False or no DISPLAY -> Agg
    if (not args.live) or (os.environ.get("DISPLAY", "") == ""):
        matplotlib.use("Agg")

    # Mesh & fields
    dx, dy = args.Lx / args.Nx, args.Ly / args.Ny
    mesh = Grid2D(dx=dx, dy=dy, nx=args.Nx, ny=args.Ny)
    C = CellVariable(name="C", mesh=mesh, value=0.0, hasOld=True)
    Q = CellVariable(name="Q", mesh=mesh, value=0.0)

    # Inlet Dirichlet on left; else natural (zero-gradient)
    C.constrain(0.0, mesh.facesLeft)

    # Velocity on faces
    velocity_face = FaceVariable(mesh=mesh, rank=1, value=(args.U_mean[0], args.U_mean[1]))

    # Upwind convection (fallback to central if unavailable)
    try:
        from fipy.terms import UpwindConvectionTerm
        conv_term = UpwindConvectionTerm(coeff=velocity_face)
    except Exception:
        try:
            from fipy import UpwindConvectionTerm as _Up
            conv_term = _Up(coeff=velocity_face)
        except Exception:
            from fipy import ConvectionTerm
            conv_term = ConvectionTerm(coeff=velocity_face)

    eq = TransientTerm() + conv_term == DiffusionTerm(coeff=args.D) + Q

    # Coordinates cache
    Xc = np.array(mesh.cellCenters[0])
    Yc = np.array(mesh.cellCenters[1])
    area_cell = dx * dy

    # Sources
    sources = build_sources(args)
    stencils = [gaussian_stencil(sx, sy, sig, args.gauss_cutoff, dx, dy, args.Nx, args.Ny, Xc, Yc)
                for (sx, sy, q, t0, t1, sig) in sources]
    Qbuf = np.zeros(mesh.numberOfCells, dtype=float)

    def set_sources(tnow: float):
        Qbuf.fill(0.0)
        for k, (sx, sy, q, t0, t1, _sig) in enumerate(sources):
            if t0 <= tnow <= t1:
                for idx, w in stencils[k]:
                    Qbuf[idx] += (q * w) / area_cell
        Q.setValue(Qbuf)

    # Sensors (~ target area)
    nNx, ax, xs = make_regular_grid_positions(args.Lx, args.sensor_area)
    nNy, ay, ys = make_regular_grid_positions(args.Ly, args.sensor_area)
    sensor_coords = [(i, j, float(xv), float(yv)) for j, yv in enumerate(ys) for i, xv in enumerate(xs)]
    SENSOR_IDX = [(ix, iy, nearest_cell_index(xv, yv, Xc, Yc)) for (ix, iy, xv, yv) in sensor_coords]
    det_time = np.full((nNx, nNy), np.nan, dtype=float)
    print(f"[info] sensors: {nNx} x {nNy} = {nNx*nNy} nodes (spacing ≈ {ax:.2f}×{ay:.2f} m)")

    USE_SENSOR_TAU = args.sensor_tau > 0.0
    sensor_tau = max(args.sensor_tau, 1e-9)
    sensor_state = np.zeros(len(SENSOR_IDX), dtype=float)

    # Wind
    xf = np.array(mesh.faceCenters[0])
    yf = np.array(mesh.faceCenters[1])

    def U_from_csv_builder(csv_path: str, has_uv: bool):
        rows = []
        with open(csv_path, "r", newline="") as f:
            for r in csv.reader(f):
                if not r or str(r[0]).strip().startswith("#"):
                    continue
                rows.append(r)
        if not rows:
            raise ValueError(f"Empty CSV: {csv_path}")
        # drop header if needed
        try:
            float(rows[0][0])
        except ValueError:
            rows = rows[1:]
        rows.sort(key=lambda r: float(r[0]))
        ts, Uts, Vts = [], [], []
        for r in rows:
            if has_uv:
                tsec, u10, v10 = float(r[0]), float(r[1]), float(r[2])
            else:
                tsec, spd, ddeg = float(r[0]), float(r[1]), float(r[2])
                # meteorological FROM-deg (0=N, 90=E) -> math angle (0=+x), TO-vector
                theta = math.radians(270.0 - ddeg)
                u10 = spd * math.cos(theta)
                v10 = spd * math.sin(theta)
            ts.append(tsec); Uts.append(u10); Vts.append(v10)
        ts = np.array(ts, dtype=float)
        Uts = np.array(Uts, dtype=float)
        Vts = np.array(Vts, dtype=float)
        def U_of_t(t: float):
            u = np.interp(t, ts, Uts, left=Uts[0], right=Uts[-1])
            v = np.interp(t, ts, Vts, left=Vts[0], right=Vts[-1])
            return u, v
        Ubar = max(np.hypot(Uts, Vts).mean(), 1e-6)
        return U_of_t, Ubar

    if args.wind == "csv":
        U_of_t, Ubar_for_sigma = U_from_csv_builder(args.csv, args.csv_has_uv)
        base_u, base_v = args.U_mean  # used only if noise enabled later (we keep CSV only)
        def wind_base(t): return U_of_t(t)
    else:
        base_u, base_v = args.U_mean
        Ubar_for_sigma = max(math.hypot(*args.U_mean), 1e-6)
        def wind_base(t): return base_u, base_v

    # Divergence-free stochastic "forest" wind (RMS-intensity scaling)
    rng = np.random.default_rng(args.forest_seed)
    M = args.forest_modes
    Lx_c, Ly_c = args.forest_corr
    k0x = 2.0 * np.pi / max(Lx_c, 1e-6)
    k0y = 2.0 * np.pi / max(Ly_c, 1e-6)

    k_mag  = rng.uniform(0.6, 1.6, M) * math.sqrt(k0x * k0y)
    theta  = rng.uniform(0.0, 2*np.pi, M)
    kx, ky = k_mag*np.cos(theta), k_mag*np.sin(theta)
    omega  = rng.uniform(0.5, 2.0, M) * (1.0 / max(args.forest_tau, 1e-6))
    phi    = rng.uniform(0.0, 2*np.pi, M)

    sigma  = args.forest_intensity * Ubar_for_sigma
    a0     = 2.0 * sigma / math.sqrt(max(M, 1))

    def _prime_once(t):
        phase = np.outer(kx, xf) + np.outer(ky, yf) + (omega[:, None]*t + phi[:, None])
        kn = np.maximum(np.hypot(kx, ky), 1e-9)
        u_p = -np.sum((a0 * ky / kn)[:, None] * np.sin(phase), axis=0)
        v_p =  np.sum((a0 * kx / kn)[:, None] * np.sin(phase), axis=0)
        return u_p, v_p

    # Calibrate RMS of primes to exactly match intensity*Ubar
    up0, vp0 = _prime_once(0.0)
    prime_rms = float(np.sqrt((up0**2 + vp0**2).mean()))
    scale = 0.0 if prime_rms < 1e-12 else (Ubar_for_sigma * args.forest_intensity) / prime_rms

    def wind_field_at_faces(t, u_base, v_base):
        if args.wind == "csv" and args.forest_intensity <= 0.0:
            # pure CSV wind (no noise)
            return (np.full_like(xf, u_base, dtype=float),
                    np.full_like(yf, v_base, dtype=float))
        # add div-free primes
        phase = np.outer(kx, xf) + np.outer(ky, yf) + (omega[:, None]*t + phi[:, None])
        kn = np.maximum(np.hypot(kx, ky), 1e-9)
        u_prime = -np.sum((a0 * ky / kn)[:, None] * np.sin(phase), axis=0)
        v_prime =  np.sum((a0 * kx / kn)[:, None] * np.sin(phase), axis=0)
        return (u_base + scale * u_prime, v_base + scale * v_prime)

    # Initial dt upper bound from mean+3σ
    U_bound0 = float(np.hypot(*args.U_mean)) + 3.0 * args.forest_intensity * Ubar_for_sigma
    dt = safe_dt(U_bound0, dx, dy, args.D, args.safety)
    print(f"[info] initial dt ≈ {dt:.3e} s  | cell size = {dx:.2f}×{dy:.2f} m")

    # ---------- Plot setup ----------
    def field_to_image(arr1d):
        # FiPy returns flattened in scanning order compatible with reshape(Ny, Nx)
        return np.asarray(arr1d).reshape((args.Ny, args.Nx))

    plt.ion() if args.live else None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    if args.plot_log:
        norm = mcolors.LogNorm(vmin=args.cmin, vmax=args.cmax)
    else:
        vmax = args.clinmax if args.clinmax is not None else (args.C_thresh * 10.0)
        norm = mcolors.Normalize(vmin=0.0, vmax=vmax)

    C2D = field_to_image(C.value)
    im1 = ax1.imshow(np.clip(C2D, args.cmin*0.5, None) if args.plot_log else C2D,
                     origin='lower', extent=[0, args.Lx, 0, args.Ly],
                     aspect='equal', norm=norm)
    cb1 = fig.colorbar(im1, ax=ax1, label='concentration (a.u.)')
    for (sx, sy, *_r) in [(s[0], s[1], None) for s in sources]:
        ax1.scatter([sx], [sy], marker='*', s=80)
    ax1.set_title('Concentration (live)'); ax1.set_xlabel('x [m]'); ax1.set_ylabel('y [m]')
    if args.draw_sensors:
        ax1.scatter([c[2] for c in sensor_coords], [c[3] for c in sensor_coords], marker='^', s=8)

    extent_s = [xs.min()-ax/2, xs.max()+ax/2, ys.min()-ay/2, ys.max()+ay/2]
    data_det = np.ma.masked_invalid(det_time.T)  # (Ny,Nx) style
    im2 = ax2.imshow(data_det, origin='lower', extent=extent_s, aspect='equal', vmin=0.0, vmax=args.T_end)
    try: im2.cmap.set_bad('lightgray')
    except: pass
    cb2 = fig.colorbar(im2, ax=ax2, label='detection time (s)')
    for (sx, sy, *_r) in [(s[0], s[1], None) for s in sources]:
        ax2.scatter([sx], [sy], marker='*', s=80)
    ax2.set_title('Sensor detection time'); ax2.set_xlabel('x [m]'); ax2.set_ylabel('y [m]')
    fig.tight_layout(); fig.canvas.draw(); fig.canvas.flush_events()

    # ---------- Time loop ----------
    t = 0.0
    next_vis_t = 0.0
    next_log_t = 0.0
    snapshots = {}
    t0_wall = time.time()

    def update_plots():
        C2 = field_to_image(C.value)
        if args.plot_log:
            im1.set_data(np.clip(C2, args.cmin*0.5, None))
        else:
            im1.set_data(C2)
        im2.set_data(np.ma.masked_invalid(det_time.T))
        fig.suptitle(f"t = {t:.1f} s", fontsize=12)
        fig.canvas.draw_idle(); fig.canvas.flush_events()

    def detection_update(C_now, dt_local):
        Cv = C_now  # 1D
        for k, (ix, iy, idx) in enumerate(SENSOR_IDX):
            if np.isnan(det_time[ix, iy]):
                if USE_SENSOR_TAU:
                    sensor_state[k] += (float(Cv[idx]) - sensor_state[k]) * (dt_local / sensor_tau)
                    val = sensor_state[k]
                else:
                    val = float(Cv[idx])
                if val >= args.C_thresh:
                    det_time[ix, iy] = t

    # printing & snapshots config
    snap_set = set(int(s) for s in args.snap) if args.snap else set()

    # early stop thresholds
    adv_time_min = args.stop_after_adv_frac * (args.Lx / max(np.hypot(*args.U_mean), 1e-9))

    # We'll track total mass & injected
    total_injected = 0.0

    step = 0
    while t < args.T_end - 1e-12:
        step += 1
        C.updateOld()
        set_sources(t)

        # wind
        u_base, v_base = wind_base(t)
        Uf, Vf = wind_field_at_faces(t, u_base, v_base)
        velocity_face.setValue((Uf, Vf))

        # dt (CFL)
        Umax = float(np.sqrt(Uf*Uf + Vf*Vf).max())
        dt = min(safe_dt(Umax, dx, dy, args.D, args.safety), args.T_end - t)
        if dt <= 1e-12:
            break

        # advance
        eq.solve(var=C, dt=dt)

        # positivity
        C.setValue(np.clip(C.value, 0.0, None))

        # mass bookkeeping (approx injected this step)
        total_injected += float(Q.value.sum()) * area_cell * dt

        # detection
        detection_update(C.value, dt)

        # log
        if t >= next_log_t:
            maxC = float(C.value.max())
            samp_idx = [idx for (_ix,_iy,idx) in SENSOR_IDX[::max(1, len(SENSOR_IDX)//50)]]  # sample small subset
            maxS = max([float(C.value[i]) for i in samp_idx]) if samp_idx else 0.0
            det_cnt = np.isfinite(det_time).sum()
            print(f"t={t:7.2f}s  dt={dt:.2e}  Umax={Umax:.2f}  max(C)={maxC:.3e}  "
                  f"max(sensor C)={maxS:.3e}  detected={det_cnt}/{det_time.size}")
            next_log_t += args.print_dt

        # snapshots
        int_t = int(t)
        if int_t in snap_set and int_t not in snapshots:
            snapshots[int_t] = np.array(C.value, dtype=float)
            if args.save_snap_png:
                arr = field_to_image(snapshots[int_t])
                plt.figure(figsize=(6,5))
                if args.plot_log:
                    plt.imshow(np.clip(arr, args.cmin*0.5, None),
                               origin='lower', extent=[0,args.Lx,0,args.Ly],
                               norm=mcolors.LogNorm(vmin=args.cmin, vmax=args.cmax))
                else:
                    vmax = args.clinmax if args.clinmax is not None else (args.C_thresh * 10.0)
                    plt.imshow(arr, origin='lower', extent=[0,args.Lx,0,args.Ly],
                               vmin=0, vmax=vmax)
                sx = [s[0] for s in sources]; sy = [s[1] for s in sources]
                plt.scatter(sx, sy, marker='*', s=80)
                plt.title(f"Snapshot t={int_t}s"); plt.xlabel('x [m]'); plt.ylabel('y [m]')
                plt.tight_layout()
                fpath = os.path.join(outdir, f"snapshot_{int_t}s.png")
                plt.savefig(fpath, dpi=160); plt.close()
                print(f"[save] {fpath}")

        # live redraw
        if args.live and t >= next_vis_t:
            update_plots()
            next_vis_t += args.vis_dt

        # early stop by mass (after some advective time has elapsed)
        total_mass = float(C.value.sum()) * area_cell
        if (t > adv_time_min) and (total_mass < args.mass_eps):
            print(f"[info] early stop at t={t:.1f}s (mass≈0, after advective window)")
            break

        t += dt

    wall_elapsed = time.time() - t0_wall

    # ---------- Report ----------
    finite = det_time[np.isfinite(det_time)]
    detected = finite.size; total = det_time.size
    ratio = 100.0 * detected / max(1, total)
    print("\n=== Sensor detection summary ===")
    print(f"total sensors = {total} | detected = {detected} ({ratio:.1f}%) at threshold {args.C_thresh:g}")
    if detected > 0:
        print(f"t_min / t_med / t_max (s) = {float(finite.min()):.2f} / "
              f"{float(np.median(finite)):.2f} / {float(finite.max()):.2f}")
    print(f"Total injected (arb.units·m²) ≈ {total_injected:.4e}")
    print(f"[info] wall-clock elapsed: {wall_elapsed:.1f} s")

    # ---------- Save results ----------
    npy_path = os.path.join(outdir, "det_time.npy")
    csv_path = os.path.join(outdir, "det_time.csv")
    np.save(npy_path, det_time)
    # save CSV with NaN preserved
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        for j in range(nNy):
            row = []
            for i in range(nNx):
                v = det_time[i, j]
                row.append("" if np.isnan(v) else f"{v:.2f}")
            w.writerow(row)
    print(f"[save] det_time.npy ({pretty_bytes(os.path.getsize(npy_path))}), "
          f"det_time.csv ({pretty_bytes(os.path.getsize(csv_path))})")

    # final refresh
    if args.live:
        # force last draw of panels
        C2 = field_to_image(C.value)
        if args.plot_log:
            im1.set_data(np.clip(C2, args.cmin*0.5, None))
        else:
            im1.set_data(C2)
        im2.set_data(np.ma.masked_invalid(det_time.T))
        fig.suptitle(f"t = {t:.1f} s (done)", fontsize=12)
        fig.canvas.draw()
        # also save a final PNG of both panels
        twin_png = os.path.join(outdir, "final_panels.png")
        fig.savefig(twin_png, dpi=160)
        print(f"[save] {twin_png}")

    # Also dump last concentration field
    c_npy = os.path.join(outdir, "C_last.npy")
    np.save(c_npy, np.array(C.value, dtype=float))
    print(f"[save] C_last.npy ({pretty_bytes(os.path.getsize(c_npy))})")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[fatal] {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
