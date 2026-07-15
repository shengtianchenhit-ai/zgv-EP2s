# -*- coding: utf-8 -*-
"""run05: SAFE(Chebyshev 配点) 交叉验证 + 离散亏损证书。
二次特征值问题  [A0 + κ A1 + κ² A2] u = 0,  κ = i ξ。
证书: 在 ZGV 处 (i) L(κ0) 最小奇异值 ≈ 0(是特征值), 且
      (ii) |v0ᴴ L'(κ0) u0| ≈ 0(左右特征向量对 L' 自正交 ⇔ 亏损 ⇔ 群速为零),
      对照常规传播点该量为 O(1)。"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from scipy.linalg import eig, svd
from lamb_core import AL, locate_zgv, newton_xi
from project_paths import OUTPUT_DIR, ensure_output_dirs

ensure_output_dirs()

def cheb(N):
    x = np.cos(np.pi*np.arange(N+1)/N)
    c = np.hstack([2., np.ones(N-1), 2.])*(-1)**np.arange(N+1)
    X = np.tile(x, (N+1, 1)).T
    dX = X - X.T
    Dm = np.outer(c, 1./c)/(dX + np.eye(N+1))
    Dm -= np.diag(Dm.sum(axis=1))
    return Dm, x

def assemble(Omega, N=48, mat=AL):
    lam = mat.lam
    D, x = cheb(N); D2 = D @ D; n = N+1
    I = np.eye(n); Z = np.zeros((n, n))
    A0 = np.block([[D2 + Omega**2*I, Z], [Z, (lam+2)*D2 + Omega**2*I]]).astype(complex)
    A1 = np.block([[Z, (lam+1)*D], [(lam+1)*D, Z]]).astype(complex)
    A2 = np.block([[(lam+2)*I, Z], [Z, I]]).astype(complex)
    for b in (0, N):                       # 边界行替换
        A0[b, :] = 0; A1[b, :] = 0; A2[b, :] = 0
        A0[b, :n] = D[b, :]; A1[b, n+b] = 1.0            # σxz = ux' + κ uz = 0
        A0[n+b, :] = 0; A1[n+b, :] = 0; A2[n+b, :] = 0
        A0[n+b, n:] = (lam+2)*D[b, :]; A1[n+b, b] = lam  # σzz = λκ ux + (λ+2) uz' = 0
    return A0, A1, A2, n

def qep_eigs(Omega, N=48):
    A0, A1, A2, n = assemble(Omega, N)
    I2 = np.eye(2*n); Z2 = np.zeros((2*n, 2*n))
    A = np.block([[Z2, I2], [-A0, -A1]])
    B = np.block([[I2, Z2], [Z2, A2]])
    w, V = eig(A, B)
    ok = np.isfinite(w)
    return w[ok], V[:2*n, ok], n

z = locate_zgv(AL, verbose=False)
Om0, xi0, C = z["Omega0"], z["xi0"], z["C"].real
out = {}

# ---- (1) 特征值对标 + 特征向量重合度 随 δΩ ----
dOms = np.array([3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4])
rel_err, overlaps = [], []
for d in dOms:
    Om = Om0 + d
    xa_R = newton_xi(Om, xi0 + C*np.sqrt(d)).real
    xa_L = newton_xi(Om, xi0 - C*np.sqrt(d)).real
    w, V, n = qep_eigs(Om)
    cand = np.argsort(np.abs(w - 1j*xi0))[:2]
    kk = w[cand]; vv = V[:, cand]
    xs = np.sort(np.imag(kk))
    rel_err.append(max(abs(xs[0]-xa_L)/xa_L, abs(xs[1]-xa_R)/xa_R))
    v1 = vv[:, 0]/np.linalg.norm(vv[:, 0]); v2 = vv[:, 1]/np.linalg.norm(vv[:, 1])
    overlaps.append(abs(np.vdot(v1, v2)))
out["safe_eig_relerr_max"] = float(max(rel_err))
out["safe_overlap_trend"] = [float(o) for o in overlaps]
print(f"[SAFE] 特征值 vs 解析根最大相对误差 = {max(rel_err):.2e}")
print(f"[SAFE] 特征向量重合度 (δΩ: 3e-2 → 1e-4): {['%.5f'%o for o in overlaps]}")

# ---- (2) 离散亏损证书: |v0ᴴ L'(κ0) u0| 在 ZGV vs 常规点 ----
def defect_certificate(Omega, kappa, N=48):
    A0, A1, A2, n = assemble(Omega, N)
    L  = A0 + kappa*A1 + kappa**2*A2
    Lp = A1 + 2*kappa*A2
    U, S, Vh = svd(L)
    u0 = Vh.conj()[-1, :]; v0 = U[:, -1]
    num = abs(v0.conj() @ (Lp @ u0))
    den = np.linalg.norm(Lp @ u0)
    return S[-1]/S[0], num/den            # (归一最小奇异值, 自正交量)

s_zgv, q_zgv = defect_certificate(Om0, 1j*xi0)
d_reg = 0.03
x_reg = newton_xi(Om0 + d_reg, xi0 + C*np.sqrt(d_reg)).real
s_reg, q_reg = defect_certificate(Om0 + d_reg, 1j*x_reg)
out.update(dict(smin_zgv=float(s_zgv), selforth_zgv=float(q_zgv),
                smin_regular=float(s_reg), selforth_regular=float(q_reg)))
out["PASS_safe"] = bool(max(rel_err) < 1e-5 and overlaps[-1] > 0.999
                        and q_zgv < 1e-4 and q_reg > 1e-2)
print(f"[证书] ZGV点:   s_min/s_max = {s_zgv:.2e},  自正交量 |v0ᴴL'u0| = {q_zgv:.2e}  (≈0 ⇒ 亏损)")
print(f"[证书] 常规点:  s_min/s_max = {s_reg:.2e},  自正交量            = {q_reg:.2e}  (O(1) ⇒ 非亏损)")

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax[0].loglog(dOms, rel_err, 'o-', color='C3')
ax[0].set_xlabel(r"$\Delta\Omega$"); ax[0].set_ylabel("SAFE vs 解析 相对误差")
ax[0].set_title("(a) 谱方法与精确色散互证")
ax[1].semilogx(dOms, overlaps, 'o-', color='C2', label='SAFE特征向量重合度')
ax[1].axhline(1, color='k', lw=.6)
ax[1].bar([1.5e-5], [q_zgv], width=1e-5, color='C1')
ax[1].text(1.1e-5, q_zgv+0.03, f"自正交量\nZGV: {q_zgv:.1e}\n常规: {q_reg:.2f}", fontsize=8)
ax[1].set_xlabel(r"$\Delta\Omega$"); ax[1].set_title("(b) 亏损证书: 重合→1, 自正交量→0")
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUTPUT_DIR / "fig5_safe.png", dpi=160)
results_file = OUTPUT_DIR / "results_05.json"
with results_file.open("w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2, ensure_ascii=False)
print(f"[OK] {OUTPUT_DIR / 'fig5_safe.png'} / {results_file} 已生成")
