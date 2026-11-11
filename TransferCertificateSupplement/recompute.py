"""Recompute Table A-XXIV from the accompanying batch statistics.

Requires Python 3.9+ and NumPy. All paths are relative to this script.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

# Conservative envelopes for population 50 and shaping in [exp(-1), exp(1)].
# Their definitions and derivation are given in Appendix A.5.
UTILITY_HALF_RANGE = 7.10
WEIGHT_SQUARE_SUM = 0.122
POPULATION = 50


def kernel_second_moment(a, b, c, e):
    """E[(S_v S_w + d_v d_w log p)^2] for independent standard normals.

    a=v_mu/sigma, b=v_logsigma, c=w_mu/sigma, e=w_logsigma.
    Hermite chaoses of degrees 2, 3, 4 are mutually orthogonal.
    """
    a2, c2, b2, e2 = (float(x @ x) for x in (a, c, b, e))
    ac, be = float(a @ c), float(b @ e)
    degree2 = a2*c2 + ac**2 + 8*np.sum(a*c*b*e) + 8*np.sum(b*b*e*e)
    degree3 = 2*(a2*e2+c2*b2+2*ac*be) + 4*np.sum((a*e+c*b)**2)
    degree4 = 4*(b2*e2+be**2) + 16*np.sum(b*b*e*e)
    return float(max(0, degree2+degree3+degree4))


def directional_bound(v, w, sigma_lower):
    """Uniform absolute Hessian bilinear bound; uses coordinatewise scales."""
    dim=len(sigma_lower)
    a=np.abs(v[:dim])/sigma_lower; b=np.abs(v[dim:])
    c=np.abs(w[:dim])/sigma_lower; e=np.abs(w[dim:])
    return UTILITY_HALF_RANGE*np.sqrt(kernel_second_moment(a,b,c,e))


def euclidean_bound(sigma_lower):
    inv=1/float(np.min(sigma_lower))**2
    return UTILITY_HALF_RANGE*(inv+2+np.sqrt((inv-2)**2+8*inv/np.pi))


def ratio_product_moment(m1,l1,m2,l2):
    """E_p0[(q1/p0)(q2/p0)] in reference-standardized coordinates."""
    q1=np.exp(-2*l1);q2=np.exp(-2*l2)
    prec=q1+q2-1
    if np.any(prec<=0): return np.inf
    linear=m1*q1+m2*q2
    logval=np.sum(-l1-l2-.5*m1*m1*q1-.5*m2*m2*q2
                  +.5*linear*linear/prec-.5*np.log(prec))
    return float(np.exp(logval))


def derivative_second_moment(m,l,dmu_standard,dlog):
    """Analytic batch second-moment upper bound for sum w r S_d."""
    scale=np.exp(l);denom=2-scale*scale
    if np.any(denom<=0): return np.inf
    zmean=m*scale/denom; zvar=1/denom
    a=dmu_standard/scale;b=dlog
    mean=np.sum(a*zmean+b*(zmean*zmean+zvar-1))
    var=np.sum((a+2*b*zmean)**2*zvar+2*b*b*zvar*zvar)
    return POPULATION*WEIGHT_SQUARE_SUM*ratio_product_moment(m,l,m,l)*(mean*mean+var)


def gain_second_moment(m0,l0,m1,l1):
    q=ratio_product_moment(m0,l0,m0,l0)+ratio_product_moment(m1,l1,m1,l1)-2*ratio_product_moment(m0,l0,m1,l1)
    return POPULATION*WEIGHT_SQUARE_SUM*max(q,0)


def softlog_lower(samples, second_moment, delta):
    """Finite-sample one-sided mean bound using a known raw second moment.

    exp(psi(x)) <= 1+x+x^2/2, independence is across original-size batches.
    Thus mu >= mean(psi(alpha X))/alpha-alpha V/2-log(1/delta)/(n alpha).
    """
    x=np.asarray(samples,dtype=float)
    if not np.isfinite(second_moment) or second_moment<=0: return -np.inf
    alpha=np.sqrt(2*np.log(1/delta)/(len(x)*second_moment))
    ax=alpha*x
    psi=np.sign(ax)*np.log1p(np.abs(ax)+ax*ax/2)
    return float(np.mean(psi)/alpha-alpha*second_moment/2-np.log(1/delta)/(len(x)*alpha))


FIELDS = [
    "state_id", "instance", "trajectory", "checkpoint", "task", "rho", "active",
    "batches", "eq14_margin_lower", "path_margin_before_correction",
    "path_error_correction", "path_margin", "path_gain_lower",
    "endpoint_lower_before_correction", "endpoint_error_correction",
    "endpoint_gain_lower", "path_pass", "endpoint_pass",
]


def evaluate(state, data, n, cfg):
    """Apply Appendix A.5 bounds at one prespecified sample size."""
    sid = state["state_id"]
    sigma = np.asarray(state["sigma"])
    dim = len(sigma)
    p = np.asarray(state["p_reconstructed"])
    d = np.asarray(state["d_reconstructed"])
    rho = state["rho"]
    P, D = p[:dim] / sigma, d[:dim] / sigma
    pl, dl = p[dim:], d[dim:]
    fractions = cfg["grid_fractions"]
    delta = cfg["family_error_probability"] / (
        len(cfg["states"]) * cfg["quantities_per_state_per_stage"]
        * len(cfg["batch_sizes"])
    )
    derivative = data[sid + "_derivative"][:n]
    gain = data[sid + "_gain"][:n]
    alignment = data[sid + "_alignment"][:n]
    assert derivative.shape == (n, len(fractions))
    assert gain.shape == alignment.shape == (n,)
    assert all(np.all(np.isfinite(x)) for x in [derivative, gain, alignment])
    lower = []
    for j, fraction in enumerate(fractions):
        m, ell = P + rho * fraction * D, pl + rho * fraction * dl
        V = derivative_second_moment(m, ell, D, dl)
        lower.append(softlog_lower(derivative[:, j], V, delta))
    sigma_path = sigma * np.exp(pl + np.minimum(0, rho * dl))
    Kdd = directional_bound(d, d, sigma_path)
    grid_penalty = Kdd * rho / (len(fractions) - 1) / 2
    path_before = float(min(lower) - grid_penalty)
    Vgain = gain_second_moment(P, pl, P + rho * D, pl + rho * dl)
    endpoint_before = softlog_lower(gain, Vgain, delta)

    # Deterministic transport from reconstructed to source-gradient directions.
    actual_p = np.asarray(state["p_actual"])
    actual_d = np.asarray(state["d_actual"])
    dp, dd = actual_p - p, actual_d - d
    sigma_union = sigma * np.exp(np.minimum.reduce([
        pl, pl + rho * dl,
        actual_p[dim:], actual_p[dim:] + rho * actual_d[dim:],
    ]))
    def fisher_norm(v):
        return float(np.sqrt(np.sum((v[:dim] / sigma_union)**2)
                             + 2 * np.sum(v[dim:]**2)))
    correction_D = (
        UTILITY_HALF_RANGE * fisher_norm(dd)
        + directional_bound(dp, d, sigma_union)
        + rho * directional_bound(dd, d, sigma_union)
    )
    correction_Phi = UTILITY_HALF_RANGE * (
        2 * fisher_norm(dp) + rho * fisher_norm(dd)
    )
    path = path_before - correction_D
    endpoint = endpoint_before - correction_Phi

    # Original Eq. (14) screen on the sampled reconstructed directions.
    V_A = derivative_second_moment(np.zeros(dim), np.zeros(dim), D, dl)
    A_lower = softlog_lower(alignment, V_A, delta)
    sigma_region = sigma * np.exp(np.minimum.reduce([
        np.zeros(dim), pl, pl + cfg["rho_max"] * dl,
    ]))
    L = euclidean_bound(sigma_region)
    cost = np.linalg.norm(p) * np.linalg.norm(d) + rho * np.linalg.norm(d)**2 / 2
    result = {key: state[key] for key in FIELDS[:7]}
    result.update(
        batches=n, eq14_margin_lower=A_lower - L * cost,
        path_margin_before_correction=path_before,
        path_error_correction=correction_D, path_margin=path,
        path_gain_lower=rho * path,
        endpoint_lower_before_correction=endpoint_before,
        endpoint_error_correction=correction_Phi, endpoint_gain_lower=endpoint,
        path_pass=bool(path > 0), endpoint_pass=bool(endpoint > 0),
    )
    return result


def verify_reference(rows, path):
    """Check every reported margin, correction, and classification."""
    with path.open(newline="") as stream:
        reference = {r["state_id"]: r for r in csv.DictReader(stream)}
    assert len(reference) == len(rows) == 60
    labels = {"state_id", "instance"}
    booleans = {"active", "path_pass", "endpoint_pass"}
    for row in rows:
        saved = reference[row["state_id"]]
        for field in FIELDS:
            value, expected = row.get(field, ""), saved[field]
            if field in labels:
                assert value == expected, (row["state_id"], field)
            elif field in booleans:
                assert bool(value) == (expected == "True"), (row["state_id"], field)
            elif expected == "":
                assert value == "", (row["state_id"], field)
            else:
                assert np.isclose(float(value), float(expected), rtol=1e-9, atol=1e-12), (
                    row["state_id"], field, value, expected,
                )


def screen_eq14(path):
    """Recompute all 1500 point-estimate margins, including analytic L."""
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1500
    positive = 0
    for row in rows:
        projections = np.array([float(row[f"alignment_batch_{i:02d}"]) for i in range(1, 21)])
        assert np.isfinite(projections).all()
        A = np.mean(projections)
        L = euclidean_bound(np.array([float(row["sigma_min"])]))
        pnorm, dnorm, rho = (float(row[k]) for k in ["p_norm", "d_norm", "rho"])
        margin = A - L * (pnorm * dnorm + rho * dnorm**2 / 2)
        positive += bool(row["active"] == "True" and margin > 0)
    assert positive == 0
    return len(rows), positive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Optional directory for recomputed CSVs")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    cfg = json.loads((here / "protocol.json").read_text())
    assert cfg["population"] == POPULATION
    assert cfg["utility_half_range"] == UTILITY_HALF_RANGE
    assert cfg["weight_square_sum_bound"] == WEIGHT_SQUARE_SUM
    assert cfg["batch_sizes"] == [4096, 16384]
    assert cfg["grid_fractions"] == np.linspace(0, 1, 9).tolist()
    states = cfg["states"]
    assert len(states) == len({s["state_id"] for s in states}) == 60
    rows = []
    extended = 0
    with np.load(here / "batch_statistics.npz", allow_pickle=False) as data:
        assert len(data.files) == 3 * sum(s["active"] for s in states)
        for state in states:
            if not state["active"]:
                assert state["rho"] == 0
                row = {key: state[key] for key in FIELDS[:7]}
                row.update(batches=0, path_pass=False, endpoint_pass=False)
            else:
                n = len(data[state["state_id"] + "_gain"])
                first = evaluate(state, data, 4096, cfg)
                needs_extension = not first["path_pass"]
                assert n == (16384 if needs_extension else 4096), state["state_id"]
                extended += needs_extension
                row = evaluate(state, data, n, cfg) if needs_extension else first
            rows.append(row)
    assert extended == 16
    verify_reference(rows, here / "statewise_certificates.csv")
    screen_count, screen_passes = screen_eq14(here / "eq14_screen_inputs.csv")
    summary = []
    for instance in ["CEC19-MaTSO1", "WCCI22-MaTSO10"]:
        for checkpoint in [.2, .5, "Total"]:
            group = [r for r in rows if r["instance"] == instance and (
                checkpoint == "Total" or r["checkpoint"] == checkpoint)]
            summary.append(dict(
                instance=instance, checkpoint=checkpoint,
                active=sum(r["active"] for r in group),
                path=sum(r["path_pass"] for r in group),
                endpoint=sum(r["endpoint_pass"] for r in group),
            ))
    expected = [(12,12,12),(15,1,2),(27,13,14),(9,8,8),(12,12,12),(21,20,20)]
    assert [(r["active"],r["path"],r["endpoint"]) for r in summary] == expected
    print("Verified all 60 statewise records and the 16 prespecified sampling extensions.")
    print("Instance           Checkpoint  Active  Path  Endpoint")
    for r in summary:
        checkpoint = "Total" if r["checkpoint"] == "Total" else f'{r["checkpoint"]:.0%}'
        print(f'{r["instance"]:<19}{checkpoint:>10}{r["active"]:>8}{r["path"]:>6}{r["endpoint"]:>10}')
    print(f"Eq. (14) point-estimate screen: {screen_passes} passing updates in {screen_count} states.")
    print("Eq. (20): 33/48 active states. Endpoint gain: 34/48. Inactive states: 12.")
    print("Simultaneous confidence coverage: at least 95% over the tested active subset.")
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, items, fields in [
            ("statewise_certificates.csv", rows, FIELDS),
            ("table_A_XXIV.csv", summary, list(summary[0])),
        ]:
            with (args.output_dir / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(items)


if __name__ == "__main__":
    main()
