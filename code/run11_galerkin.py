# -*- coding: utf-8 -*-
"""run11_galerkin.py — 第三轮意见2: 结构保持 spectral-Galerkin 离散.
弱形式(分部积分, traction-free 为自然BC, 无需施加边界条件):
  t[u,v] = K + xi*G1 + xi^2*G2 - Omega^2*M, 其中
  K  = ∫ c55 ux' vx'* + c33 uz' vz'*
  G1 = i∫ [c55 uz vx'* + c13 ux vz'* - c13 uz' vx* - c55 ux' vz*]   (Hermitian)
  G2 = ∫ c11 ux vx* + c55 uz vz*                                    (>0)
  M  = ∫ ux vx* + uz vz*
基: Legendre P_0..P_P 每分量; Gauss-Legendre 积分精确装配.
Hermitian pencil => 左零向量 = 右零向量 = u0 (自伴结构的关键简化).
报告(铝 + 硅[100]): ||Gj-Gj^H||/||Gj||, lam_min(G2), u0^H G_xi u0,
  q_G = u0^H(G_xi u1 + G2 u0), Jordan残差, Omega''(与collocation对照), 根分裂.
"""
import json, numpy as np
from numpy.linalg import norm, lstsq, eigvalsh, svd
from numpy.polynomial import legendre as L
from scipy.linalg import eig, eigh
from lamb_core import AL
from project_paths import OUTPUT_DIR, ensure_output_dirs

ensure_output_dirs()

def build_galerkin(c11, c13, c33, c55, P):
    """Legendre-Galerkin 矩阵: 每分量 P+1 个基, 总 2(P+1)."""
    nb = P + 1
    # Gauss-Legendre: 积分精确到 2*ng-1 >= 2P
    ng = P + 2
    xg, wg = L.leggauss(ng)
    # 基函数值与导数值 @ Gauss 节点: Phi[j,g], dPhi[j,g]
    Phi = np.zeros((nb, ng)); dPhi = np.zeros((nb, ng))
    for j in range(nb):
        c = np.zeros(nb); c[j] = 1.0
        Phi[j] = L.legval(xg, c)
        dPhi[j] = L.legval(xg, L.legder(c))
    W = wg  # 权
    def ip(A, B):    # ∫ A_j(z) B_k(z) dz -> (nb,nb)
        return (A * W) @ B.T
    Mb  = ip(Phi, Phi)        # 质量块
    Sb  = ip(dPhi, dPhi)      # 刚度块
    C10 = ip(Phi, dPhi)       # ∫ P_j P_k' 
    Z = np.zeros((nb, nb))
    # 总矩阵按 [ux; uz] 分块
    K  = np.block([[c55*Sb, Z], [Z, c33*Sb]])
    M  = np.block([[Mb, Z], [Z, Mb]])
    G2 = np.block([[c11*Mb, Z], [Z, c55*Mb]])
    # G1 = i * [ 0, c13*C10 - c55*C10^T ; c55*C10 - c13*C10^T, 0 ] 的正确组装:
    # g1[u,v] = i∫[c55 uz vx'* + c13 ux vz'* - c13 uz' vx* - c55 ux' vz*]
    # 行=v(测试), 列=u(试探). (v_x' 项 -> 行块x用dPhi):
    B_xz = c55*ip(dPhi, Phi) - c13*ip(Phi, dPhi)   # v_x 行, u_z 列: i(c55 vx'* uz - c13 vx* uz')
    B_zx = c13*ip(dPhi, Phi) - c55*ip(Phi, dPhi)   # v_z 行, u_x 列: i(c13 vz'* ux - c55 vz* ux')
    G1 = 1j*np.block([[Z, B_xz], [B_zx, Z]])
    return K, M, G1, G2, nb

def T_of(mats, Om, xi):
    K, M, G1, G2, nb = mats
    return K - Om**2*M + xi*G1 + xi**2*G2

def solve_branch(mats, xi, Om_guess):
    """固定 xi 的 Hermitian GEP: (K+xi G1+xi^2 G2) u = Om^2 M u, 取最近 Om."""
    K, M, G1, G2, nb = mats
    A = K + xi*G1 + xi**2*G2
    w, V = eigh(A, M)
    w = np.where(w > 0, w, np.inf)
    i = np.argmin(np.abs(np.sqrt(w) - Om_guess))
    return np.sqrt(w[i]), V[:, i]/norm(V[:, i])

def bordered_newton_xi(mats, Om0, xi0, u_init, tol=1e-13, itmax=40):
    """实 xi 的 bordered Newton: R=(Tu, T_xi u+Tw, c^Hu-1, c^Hw)."""
    K, M, G1, G2, nb = mats
    m = 2*nb
    c = u_init/norm(u_init)
    u = c.copy().astype(complex)
    Aug0 = np.vstack([T_of(mats, Om0, xi0), u.conj()[None, :]])
    Txi0 = G1 + 2*xi0*G2
    w = lstsq(Aug0, np.concatenate([-(Txi0 @ u), [0.0]]), rcond=None)[0]
    Om, xi = Om0, xi0
    for it in range(itmax):
        T   = T_of(mats, Om, xi)
        Txi = G1 + 2*xi*G2
        TOm = -2*Om*M
        R = np.concatenate([T @ u, Txi @ u + T @ w,
                            [c.conj() @ u - 1.0], [c.conj() @ w]])
        if norm(R) < tol:
            break
        J = np.zeros((2*m + 2, 2*m + 2), dtype=complex)
        J[:m, :m] = T
        J[:m, 2*m] = TOm @ u
        J[:m, 2*m + 1] = Txi @ u
        J[m:2*m, :m] = Txi
        J[m:2*m, m:2*m] = T
        J[m:2*m, 2*m] = TOm @ w
        J[m:2*m, 2*m + 1] = 2*(G2 @ u) + Txi @ w
        J[2*m, :m] = c.conj()
        J[2*m + 1, m:2*m] = c.conj()
        d = np.linalg.solve(J, -R)
        u += d[:m]; w += d[m:2*m]
        Om += d[2*m].real; xi += d[2*m + 1].real
    return dict(Om=Om, xi=xi, u=u/1.0, w=w, res=norm(R), it=it)

def qep_roots(mats, Om, xi_center):
    """固定 Om 的 QEP: (K-Om^2 M) + xi G1 + xi^2 G2, 取近 xi_center 的两根."""
    K, M, G1, G2, nb = mats
    m = 2*nb
    A0 = K - Om**2*M
    M0 = np.block([[np.zeros((m, m)), np.eye(m)], [-A0, -G1]])
    M1 = np.block([[np.eye(m), np.zeros((m, m))], [np.zeros((m, m)), G2]])
    wv, _ = eig(M0, M1)
    wv = wv[np.isfinite(wv)]
    return wv[np.argsort(np.abs(wv - xi_center))[:2]]

def certify_galerkin(name, c11, c13, c33, c55, xi_seed, Om_seed, P=30,
                     ref_omdd=None, ref_Om=None, ref_xi=None):
    mats = build_galerkin(c11, c13, c33, c55, P)
    K, M, G1, G2, nb = mats
    m = 2*nb
    # 结构保持性检验
    devs = {nm: norm(G - G.conj().T, 2)/max(norm(G, 2), 1e-300)
            for nm, G in (("K", K), ("M", M), ("G1", G1), ("G2", G2))}
    lmin_G2 = eigvalsh(G2).min()
    # 初解 + bordered Newton
    Omg, ug = solve_branch(mats, xi_seed, Om_seed)
    r = bordered_newton_xi(mats, Omg, xi_seed, ug)
    Om0, xi0, u, w = r["Om"], r["xi"], r["u"], r["w"]
    u = u/norm(u)
    T   = T_of(mats, Om0, xi0)
    Txi = G1 + 2*xi0*G2
    # 与 u 尺度一致重解 w
    Aug = np.vstack([T, u.conj()[None, :]])
    w = lstsq(Aug, np.concatenate([-(Txi @ u), [0.0]]), rcond=None)[0]
    # 结构保持变分量: Hermitian => v0=u0
    selforth = abs(u.conj() @ (Txi @ u))/norm(Txi @ u)
    qG = (u.conj() @ (Txi @ w + G2 @ u))         # T_xixi = 2 G2
    qG_hat = abs(qG)/(norm(Txi @ w) + norm(G2 @ u))
    den = u.conj() @ ((-2*Om0*M) @ u)
    omdd = (-2*qG/den).real
    rJ = norm(T @ w + Txi @ u)/norm(Txi @ u)
    # kernel gap: Galerkin T 在 EP 处的最小两个奇异值(支持 simple-kernel 假设)
    sv = svd(T, compute_uv=False)
    sigma_min, sigma_next = sv[-1], sv[-2]
    kgap = sigma_next/max(sv[0], 1e-300)
    # 位置误差 vs 更高阶 P+8 参考
    mats_hi = build_galerkin(c11, c13, c33, c55, P+8)
    Omh, uh = solve_branch(mats_hi, xi0, Om0)
    rh = bordered_newton_xi(mats_hi, Omh, xi0, uh)
    pos_err = abs(Om0-rh["Om"]) + abs(xi0-rh["xi"])
    # 根分裂
    dOs = np.array([2e-4, 1e-3, 5e-3])
    C_op = np.sqrt(2.0/omdd)
    sp = []
    for d in dOs:
        rr = qep_roots(mats, Om0 + d, xi0)
        sp.append(abs(rr[0].real - rr[1].real)/(2*np.sqrt(d)))
    print(f"\n===== {name} (Galerkin, P={P}, dim={m}) =====")
    print("Hermitian偏差 ||G-G^H||/||G||:",
          {k: f"{v:.1e}" for k, v in devs.items()})
    print(f"lam_min(G2) = {lmin_G2:.4e}  (>0)")
    print(f"EP: Om0={Om0:.9f}  xi0={xi0:.9f}  newton_res={r['res']:.1e}")
    if ref_Om:
        print(f"  vs collocation: dOm={abs(Om0-ref_Om):.2e}  dxi={abs(xi0-ref_xi):.2e}")
    print(f"自正交 |u0^H G_xi u0|/||G_xi u0|| = {selforth:.2e}")
    print(f"q_G(归一化) = {qG_hat:.3e}   Omega''(Galerkin) = {omdd:.6f}")
    if ref_omdd:
        print(f"  vs collocation Omega''={ref_omdd}: 相对差 {abs(omdd-ref_omdd)/ref_omdd:.2e}")
    print(f"Jordan残差(相对) = {rJ:.2e}")
    print(f"kernel gap: sigma_min={sigma_min:.2e} sigma_next={sigma_next:.2e} "
          f"ratio(next/max)={kgap:.2e}")
    print(f"位置误差 vs P+8: {pos_err:.2e}")
    print(f"q_G(未归一)= {abs(qG):.4e}   根分裂 C_eff={[f'{c_:.6f}' for c_ in sp]} "
          f"vs C_op={C_op:.6f}")
    return dict(name=name, devs={k: float(v) for k, v in devs.items()},
                lmin_G2=float(lmin_G2), Om0=float(Om0), xi0=float(xi0),
                selforth=float(selforth), q_hat=float(qG_hat), q_abs=float(abs(qG)),
                omdd=float(omdd), rJ=float(rJ), C_op=float(C_op),
                sigma_min=float(sigma_min), sigma_next=float(sigma_next),
                kernel_gap=float(kgap), pos_err=float(pos_err),
                C_eff=[float(c_) for c_ in sp], newton_res=float(r["res"]))

lam = AL.lam
out = {}
out["Al"] = certify_galerkin("铝", lam+2, lam, lam+2, 1.0, 0.791, 2.89,
                             ref_omdd=1.208642,
                             ref_Om=2.890028961, ref_xi=0.790958549)
C11, C12, C44 = 165.7, 63.9, 79.6
out["Si100"] = certify_galerkin("硅[100]", C11/C44, C12/C44, C11/C44, 1.0,
                                0.897, 2.174, ref_omdd=0.753912,
                                ref_Om=2.17409363, ref_xi=0.89736995)
# v5意见6: 补 Si[110] 结构保持验证. [110]旋转刚度(/C44):
# c11'=(C11+C12+2C44)/2=194.4, c13'=C12=63.9, c33'=C11=165.7, c55'=C44=79.6
c11p = (C11 + C12 + 2*C44)/2.0
out["Si110"] = certify_galerkin("硅[110]", c11p/C44, C12/C44, C11/C44, 1.0,
                                0.824, 2.187, ref_omdd=0.780067,
                                ref_Om=2.18739476, ref_xi=0.82425211)
galerkin_file = OUTPUT_DIR / "galerkin_r3.json"
with galerkin_file.open("w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=1)
print(f"\n[SAVED] {galerkin_file}")
