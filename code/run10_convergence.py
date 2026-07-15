# -*- coding: utf-8 -*-
"""run10_convergence.py — 第二轮审稿 #5/#6: 用单一运行、显式定义重生成
Figure 5 与 Table IV 的收敛数据, 并量化配点矩阵的 Hermitian 偏差.

定义(将写入正文):
- 参考解: N_ref=80 的 bordered-Newton 解 (Omega*, kappa*, u*, w*).
- 位置误差(N): |Omega_N - Omega*| + |xi_N - xi*|.
- Jordan 残差(N): 把 (u_N, w_N) 重心插值到 N=80 CGL 网格 -> (ũ, w̃),
    rJ = || L80(Ω_N,κ_N) w̃ + ∂κL80 ũ || / || ∂κL80 ũ ||   (欧氏范数)
- 自正交(N): |v0^H ∂κL80 ũ| / (||v0|| ||∂κL80 ũ||),
    v0 = L80(Ω_N,κ_N) 的最小奇异左向量.
- w_N 在每个 N 上用 [L; u^H] w = [-∂κL u; 0] 最小二乘重解, 与归一化 u_N 尺度一致.
- Hermitian 偏差: ||G_j - G_j^H||_2 / ||G_j||_2, 对全矩阵与仅内部行分别报告.
"""
import json, numpy as np
from numpy.linalg import svd, norm, lstsq
from aniso_core import cheb, assemble_sagittal, sym_branch_Omegas, zgv_newton, L_of
from lamb_core import AL
from project_paths import OUTPUT_DATA_DIR, OUTPUT_DIR, ensure_output_dirs

ensure_output_dirs()

lam = AL.lam
NS = [12, 16, 20, 24, 32, 40, 48, 64]
NREF = 80

def cgl_nodes(N):
    return np.cos(np.pi*np.arange(N+1)/N)

def bary_weights(N):
    w = np.ones(N+1); w[0] = w[N] = 0.5
    w *= (-1.0)**np.arange(N+1)
    return w

def bary_interp(xs, fs, xt):
    """CGL 重心插值: xs 源节点, fs 值, xt 目标点."""
    w = bary_weights(len(xs)-1)
    out = np.zeros(len(xt), dtype=complex)
    for i, x in enumerate(xt):
        d = x - xs
        j = np.argmin(np.abs(d))
        if abs(d[j]) < 1e-14:
            out[i] = fs[j]
        else:
            t = w/d
            out[i] = (t @ fs)/t.sum()
    return out

def solve_at(N, xi_seed=0.79, window=(2.6, 3.1)):
    mats = assemble_sagittal(lam+2, lam, lam+2, 1.0, N)
    n = mats[4]; m = 2*n
    br = sym_branch_Omegas(mats, xi_seed, window=window)
    r = zgv_newton(mats, br[0][0], xi_seed,
                   u=br[0][1][:m]/norm(br[0][1][:m]))
    Om, xi = r["Omega0"].real, r["xi0"].real
    kap = 1j*xi
    A0f, B0f, A1f, A2f = mats[0], mats[1], mats[2], mats[3]
    L = L_of(mats, Om, kap); Lk = A1f + 2*kap*A2f
    u = r["u0"]
    Aug = np.vstack([L, u.conj()[None, :]])
    w = lstsq(Aug, np.concatenate([-(Lk @ u), [0.0]]), rcond=None)[0]
    return dict(N=N, mats=mats, n=n, Om=Om, xi=xi, u=u, w=w)

print("[run10] 求各阶解 ...")
sols = {N: solve_at(N) for N in NS + [NREF]}
ref = sols[NREF]
zt = cgl_nodes(NREF)
A0R, B0R, A1R, A2R = ref["mats"][0], ref["mats"][1], ref["mats"][2], ref["mats"][3]
nR = ref["n"]

rows = []
for N in NS:
    s = sols[N]
    pos = abs(s["Om"] - ref["Om"]) + abs(s["xi"] - ref["xi"])
    zs = cgl_nodes(N)
    # 分量插值到 N=80 网格
    def up(v):
        return np.concatenate([bary_interp(zs, v[:s["n"]], zt),
                               bary_interp(zs, v[s["n"]:2*s["n"]], zt)])
    ut, wt = up(s["u"]), up(s["w"])   # 保持链对尺度一致, 不单独归一化
    kap = 1j*s["xi"]
    L80 = L_of(ref["mats"], s["Om"], kap)
    Lk80 = A1R + 2*kap*A2R
    rJ = norm(L80 @ wt + Lk80 @ ut)/norm(Lk80 @ ut)
    U, S, Vh = svd(L80)
    v0 = U[:, -1]
    so = abs(v0.conj() @ (Lk80 @ ut))/(norm(v0)*norm(Lk80 @ ut))
    rows.append((N, pos, rJ, so))
    print(f"N={N:3d}: pos={pos:.2e}  rJ={rJ:.2e}  selforth={so:.2e}")

# Hermitian 偏差 (N=48 为例; 全矩阵 vs 仅内部行)
m48 = sols[48]["mats"]; n48 = sols[48]["n"]
names = ["A0", "B0", "A1", "A2"]
herm = {}
for k, G in enumerate(m48[:4]):
    dev_full = norm(G - G.conj().T, 2)/max(norm(G, 2), 1e-300)
    # 内部行: 去掉边界行(每块的首末行)
    b = [0, n48-1, n48, 2*n48-1]
    keep = [i for i in range(2*n48) if i not in b]
    Gi = G[np.ix_(keep, keep)]
    dev_int = norm(Gi - Gi.conj().T, 2)/max(norm(Gi, 2), 1e-300)
    herm[names[k]] = (dev_full, dev_int)
    print(f"Hermitian偏差 {names[k]}: 全={dev_full:.2e}  内部行={dev_int:.2e}")

import csv
convergence_csv = OUTPUT_DATA_DIR / "Figure5_spectral_convergence.csv"
with convergence_csv.open("w", newline="", encoding="utf-8-sig") as f:
    f.write("# Figure 5 / Table IV single-source convergence data (aluminum, bordered Newton).\n")
    f.write(f"# Reference: N={NREF} bordered solution (Omega*={ref['Om']:.12f}, xi*={ref['xi']:.12f}).\n")
    f.write("# position_error = |Omega_N-Omega*|+|xi_N-xi*|. Residuals: order-N pair (u,w)\n")
    f.write("# barycentrically interpolated to the N=80 CGL grid and evaluated with the N=80\n")
    f.write("# matrices: rJ=||L80 w~ + dL80/dkappa u~||/||dL80/dkappa u~||;\n")
    f.write("# selforth=|v0^H dL80/dkappa u~|/(||v0|| ||dL80/dkappa u~||), v0 = smallest left\n")
    f.write("# singular vector of L80(Omega_N,kappa_N). Euclidean norms, no scaling.\n")
    w = csv.writer(f)
    w.writerow(["N_collocation_order",
                "position_error_vs_N80 [|dOmega|+|dxi|]",
                "jordan_residual_at_N80 [relative, see header]",
                "self_orthogonality_at_N80 [normalized, see header]"])
    for r_ in rows:
        w.writerow([r_[0], f"{r_[1]:.6e}", f"{r_[2]:.6e}", f"{r_[3]:.6e}"])
print(f"[SAVED] {convergence_csv}")

convergence_json = OUTPUT_DIR / "convergence_r2.json"
with convergence_json.open("w", encoding="utf-8") as handle:
    json.dump(dict(rows=[[float(x) for x in r_] for r_ in rows],
                   ref=dict(N=NREF, Om=ref["Om"], xi=ref["xi"]),
                   herm={k: [float(a), float(b)] for k, (a, b) in herm.items()}),
              handle, indent=1)
print(f"[SAVED] {convergence_json}")
