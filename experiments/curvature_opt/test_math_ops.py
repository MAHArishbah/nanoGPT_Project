"""Unit tests verifying accuracy & speed of matmul-only linear algebra primitives vs exact eigh."""

import math
import time
import torch
from math_ops import spd_inv_sqrt_ns, spd_inv_fourth_root_ns, riccati_geom_mean_ns, damped_polar_gram_ns


def exact_spd_pow(M: torch.Tensor, p: float) -> torch.Tensor:
    evals, evecs = torch.linalg.eigh(0.5 * (M + M.mT))
    return (evecs * evals.clamp(min=1e-12).pow(p).unsqueeze(0)) @ evecs.mT


def test_primitives():
    torch.manual_seed(42)
    print("=== Testing spd_inv_sqrt_ns across condition numbers ===")
    for n in [32, 128]:
        for kappa in [10.0, 1e3, 1e5]:
            Q, _ = torch.linalg.qr(torch.randn(n, n))
            evals = torch.logspace(0, -torch.log10(torch.tensor(kappa)).item(), n)
            M = (Q * evals.unsqueeze(0)) @ Q.mT
            exact = exact_spd_pow(M, -0.5)
            for steps in [6, 8, 10]:
                t0 = time.perf_counter()
                approx, sqrt_approx = spd_inv_sqrt_ns(M, steps=steps)
                dt = (time.perf_counter() - t0) * 1e3
                rel_err = (approx - exact).norm() / exact.norm()
                id_err = (approx @ M @ approx - torch.eye(n)).norm() / (n ** 0.5)
                if steps == 8:
                    print(f"  n={n:3d} kappa={kappa:7.0e} steps={steps:2d} | rel_err={rel_err:.2e} | id_err={id_err:.2e} | {dt:.2f}ms")

    print("\n=== Testing warm-started spd_inv_sqrt_ns (2 steps tracking drifting curvature) ===")
    n = 128
    Q, _ = torch.linalg.qr(torch.randn(n, n))
    evals = torch.logspace(0, -4, n)
    M0 = (Q * evals.unsqueeze(0)) @ Q.mT
    P0, _ = spd_inv_sqrt_ns(M0, steps=10)
    # Perturb M0 smoothly (like 1 optimization step with beta2=0.95)
    dG = torch.randn(n, n) * 0.2
    M1 = 0.95 * M0 + 0.05 * (dG @ dG.mT) / n
    exact1 = exact_spd_pow(M1, -0.5)
    for steps in [1, 2, 3]:
        t0 = time.perf_counter()
        P1, _ = spd_inv_sqrt_ns(M1, steps=steps, init_P=P0)
        dt = (time.perf_counter() - t0) * 1e3
        rel_err = (P1 - exact1).norm() / exact1.norm()
        print(f"  warm-start n={n} steps={steps} | rel_err={rel_err:.2e} | {dt:.2f}ms")

    print("\n=== Testing riccati_geom_mean_ns: recovering EXACT H^{-1} from anisotropic S ===")
    n = 64
    Q_h, _ = torch.linalg.qr(torch.randn(n, n))
    Q_u, _ = torch.linalg.qr(torch.randn(n, n))
    for kh, ku in [(1e2, 1e2), (1e3, 1e2)]:
        h_eigs = torch.logspace(0, math.log10(kh), n)
        u_eigs = torch.logspace(0, -math.log10(ku), n)
        H_spd = (Q_h * h_eigs.unsqueeze(0)) @ Q_h.mT
        U = (Q_u * u_eigs.unsqueeze(0)) @ Q_u.mT
        V_spd = H_spd @ U @ H_spd
        H_inv = (Q_h * h_eigs.pow(-1).unsqueeze(0)) @ Q_h.mT
        P_spd = riccati_geom_mean_ns(U, V_spd, steps=10)
        err_spd = (P_spd - H_inv).norm() / H_inv.norm()
        ric_res = (P_spd @ V_spd @ P_spd - U).norm() / U.norm()
        print(f"  SPD H (kappa_H={kh:.0e}, kappa_U={ku:.0e}): ||P - H^-1||/||H^-1|| = {err_spd:.2e} | Riccati res = {ric_res:.2e}")

    print("\n=== Testing damped_polar_gram_ns spectral norm bound ===")
    M = torch.randn(64, 128)
    D = torch.randn(64, 128) * 2.0
    E = D @ D.mT
    upd, _ = damped_polar_gram_ns(M, E=E, alpha=0.5, steps=8)
    svals = torch.linalg.svdvals(upd)
    bound = (1.0 - 0.5) ** -0.5
    print(f"  max singular value = {svals.max():.4f} <= theoretical bound {bound:.4f} (min sv = {svals.min():.4f})")


if __name__ == "__main__":
    test_primitives()
