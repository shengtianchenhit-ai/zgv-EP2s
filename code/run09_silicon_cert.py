# -*- coding: utf-8 -*-
"""run09_silicon_cert.py — 审稿意见5&9: 补齐硅板的算子级验证量.
q = v0^H (T_xi u1 + 1/2 T_xixi u0)  (离散精确, v0=左零向量, u1=iw)
  在 kappa 记号下: q = -v0^H (T_kappa w + A2 u0)
Omega'' = -2q / (v0^H T_Omega u0),  T_Omega = 2*Omega*B0
先在铝上验证(已知 omega''=1.208642), 再算硅 [100]/[110]:
  omega'', C=sqrt(2/omega''), Puiseux拟合C_fit -> C_fit^2*omega''/2-1,
  monodromy交换误差, 能流恒等式, c_g公式 vs 有限差分,
  bordered Jacobian条件数, T的最小两个奇异值(一维核间隙), 相对残差, backward error.
"""
import json, numpy as np
from numpy.linalg import svd, norm
from scipy.linalg import eig
from aniso_core import cheb, assemble_sagittal, sym_branch_Omegas, zgv_newton, L_of
from lamb_core import AL
from project_paths import OUTPUT_DIR, RESULTS_FILE, ensure_output_dirs

ensure_output_dirs()

def clencurt(N):
    theta = np.pi*np.arange(N+1)/N
    w = np.zeros(N+1); v = np.ones(N-1)
    for k in range(1, N//2 + 1):
        v -= 2.0/(4*k*k - 1)*np.cos(2*k*theta[1:N]) if k < N/2 else \
             1.0/(4*k*k - 1)*np.cos(2*k*theta[1:N])
    w[1:N] = 2.0*v/N
    w[0] = w[N] = 1.0/(N*N - 1) if N % 2 == 0 else 1.0/(N*N)
    return w

N = 48
Dmat, zg = cheb(N)
wq = clencurt(N)

def forms_gen(u, xi, Om, c11, c13, c55, n):
    """变分能流/形式 (Clenshaw-Curtis), 任意材料常数."""
    ux, uz = u[:n], u[n:2*n]
    uxp, uzp = Dmat @ ux, Dmat @ uz
    I2 = np.sum(wq*(c11*np.abs(ux)**2 + c55*np.abs(uz)**2))
    I1 = -2.0*np.sum(wq*(c13*np.imag(ux*np.conj(uzp)) + c55*np.imag(uz*np.conj(uxp))))
    uTpu = I1 + 2*xi*I2
    P = (Om/2.0)*np.sum(wq*(xi*(c11*np.abs(ux)**2 + c55*np.abs(uz)**2)
                            + c13*np.imag(uzp*np.conj(ux))
                            + c55*np.imag(uxp*np.conj(uz))))
    uMu = np.sum(wq*(np.abs(ux)**2 + np.abs(uz)**2))
    return uTpu, P, uMu

def kap_roots(mats, Om, xi_center, m):
    """QEP: 固定 Om, 取离 i*xi_center 最近的两个 kappa 根 -> xi."""
    A0f, B0f, A1f, A2f = mats[0], mats[1], mats[2], mats[3]
    A0 = A0f + Om**2*B0f
    M0 = np.block([[np.zeros((m, m)), np.eye(m)], [-A0, -A1f]])
    M1 = np.block([[np.eye(m), np.zeros((m, m))],
                   [np.zeros((m, m)), A2f]])
    wv, _ = eig(M0, M1)
    wv = wv[np.isfinite(wv)]
    return wv[np.argsort(np.abs(wv - 1j*xi_center))[:2]]/1j

def certify(name, mats, xi_seed, window, known_omdd=None):
    n = mats[4]; m = 2*n
    A0f, B0f, A1f, A2f = mats[0], mats[1], mats[2], mats[3]
    br = sym_branch_Omegas(mats, xi_seed, window=window)
    r = zgv_newton(mats, br[0][0], xi_seed,
                   u=br[0][1][:m]/norm(br[0][1][:m]))
    Om0 = r["Omega0"].real; xi0 = r["xi0"].real
    u0 = r["u0"]                          # 归一化右零向量
    kap0 = 1j*xi0
    L = L_of(mats, Om0, kap0)
    Lk = A1f + 2*kap0*A2f               # T_kappa
    TOm = 2*Om0*B0f                     # T_Omega
    # 与 u0 尺度一致地重解 w: [L; u0^H] w = [-Lk u0; 0] (最小二乘)
    Aug = np.vstack([L, u0.conj()[None, :]])
    rhs = np.concatenate([-(Lk @ u0), [0.0]])
    wch = np.linalg.lstsq(Aug, rhs, rcond=None)[0]

    # ---- 左/右零向量, 一维核间隙 ----
    U, S, Vh = svd(L)
    v0 = U[:, -1]                        # 左零向量
    u0s = Vh.conj()[-1, :]               # 右零向量(SVD)
    sv_min, sv_next = S[-1], S[-2]
    kernel_gap = sv_next / max(S[0], 1e-300)

    # ---- q 与 Omega'' (离散精确公式, v0 投影) ----
    q = -(v0.conj() @ (Lk @ wch + A2f @ u0))
    den = v0.conj() @ (TOm @ u0)
    omdd = (-2*q/den).real
    # 归一化 q(量纲无关的"非退化度")
    qhat = abs(q)/(norm(v0)*(norm(Lk @ wch) + norm(A2f @ u0)))

    # ---- Puiseux 拟合: QEP 根分裂 vs sqrt ----
    dOs = np.array([2e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3])
    splits = []
    for dO in dOs:
        rts = kap_roots(mats, Om0 + dO, xi0, m)
        splits.append(abs(rts[0].real - rts[1].real))
    splits = np.array(splits)
    # log-log 拟合指数与前置系数 2C
    pfit = np.polyfit(np.log(dOs), np.log(splits), 1)
    expo = pfit[0]
    Ceff = splits/(2.0*np.sqrt(dOs))            # C + b*dO + ...
    C_fit = np.polyfit(dOs, Ceff, 1)[1]          # 截距 = 外推到 dO->0
    C_op = np.sqrt(2.0/omdd)
    curv_id = C_fit**2*omdd/2.0 - 1.0

    # ---- Monodromy: 绕 Om0 一圈, 两根交换 ----
    rho = 5e-3; nth = 240
    th = np.linspace(0, 2*np.pi, nth)
    rts0 = kap_roots(mats, Om0 + rho, xi0, m)
    a, b = sorted(rts0, key=lambda z: z.real)
    a0, b0 = a, b
    for t in th[1:]:
        Om = Om0 + rho*np.exp(1j*t)
        rts = kap_roots(mats, Om, xi0, m)
        # 就近延拓
        if abs(rts[0]-a) + abs(rts[1]-b) <= abs(rts[1]-a) + abs(rts[0]-b):
            a, b = rts[0], rts[1]
        else:
            a, b = rts[1], rts[0]
    mono_err = max(abs(a - b0), abs(b - a0))/abs(a0 - b0)

    # ---- 能流恒等式 & c_g 公式 vs FD (常规点, EP 上方) ----
    # 材料常数从 mats 不可反推; 由调用方传入
    return dict(name=name, Om0=Om0, xi0=xi0, u0=u0, w=wch, n=n, m=m,
                omdd=omdd, qhat=qhat, C_fit=C_fit, C_op=C_op, curv_id=curv_id,
                expo=expo, mono_err=mono_err,
                res_jordan=r["res_jordan"], q_selforth=r["q_selforth"],
                sv_min=sv_min, sv_next=sv_next, kernel_gap=kernel_gap,
                mats=mats)

def flux_and_cg(cert, c11, c13, c55):
    """常规点(EP上方)的能流恒等式与 c_g vs FD; 以及 EP 处自正交."""
    mats = cert["mats"]; n = cert["n"]; m = cert["m"]
    Om0, xi0 = cert["Om0"], cert["xi0"]
    # 常规点: 沿分支取 xi = xi0 + 0.12
    xr = xi0 + 0.12
    br = sym_branch_Omegas(mats, xr, window=(Om0 - 0.15, Om0 + 0.35))
    Omr, ur = br[0][0], br[0][1][:m]; ur = ur/norm(ur)
    uTpu, P, uMu = forms_gen(ur, xr, Omr, c11, c13, c55, n)
    flux_id = abs(P/uTpu - Omr/4.0)/(Omr/4.0)
    cg_form = uTpu/(2*Omr*uMu)
    # FD: dOmega/dxi
    h = 1e-4
    Om_p = sym_branch_Omegas(mats, xr + h, window=(Omr - 0.1, Omr + 0.1))[0][0]
    Om_mm = sym_branch_Omegas(mats, xr - h, window=(Omr - 0.1, Omr + 0.1))[0][0]
    cg_fd = (Om_p - Om_mm)/(2*h)
    cg_err = abs(cg_form - cg_fd)/abs(cg_fd)
    # EP 处归一化自正交(变分)
    uTpu0, P0, _ = forms_gen(cert["u0"], xi0, Om0, c11, c13, c55, n)
    selforth_var = abs(uTpu0)/ (abs(2*xi0*np.sum(wq*(c11*np.abs(cert["u0"][:n])**2
                     + c55*np.abs(cert["u0"][n:2*n])**2))) + 1e-300)
    return flux_id, cg_err, selforth_var, P0

def bordered_cond(cert):
    """bordered Jacobian 条件数 + backward error."""
    mats = cert["mats"]; m = cert["m"]
    A0f, B0f, A1f, A2f = mats[0], mats[1], mats[2], mats[3]
    Om0, xi0 = cert["Om0"], cert["xi0"]; kap0 = 1j*xi0
    u, wv = cert["u0"], cert["w"]
    L = L_of(mats, Om0, kap0); Lk = A1f + 2*kap0*A2f; LO = 2*Om0*B0f
    c = u.conj()
    J = np.zeros((2*m + 2, 2*m + 2), dtype=complex)
    J[:m, :m] = L; J[:m, 2*m] = LO @ u; J[:m, 2*m + 1] = Lk @ u
    J[m:2*m, :m] = Lk; J[m:2*m, m:2*m] = L
    J[m:2*m, 2*m] = LO @ wv; J[m:2*m, 2*m + 1] = 2*(A2f @ u) + Lk @ wv
    J[2*m, :m] = c; J[2*m + 1, m:2*m] = c
    condJ = np.linalg.cond(J)
    # backward error (缩放不敏感): ||Lu|| / (||L|| ||u||)
    be = norm(L @ u)/(norm(L)*norm(u))
    rel_jordan = norm(Lk @ u + L @ wv)/(norm(Lk @ u) + norm(L @ wv) + 1e-300)
    return condJ, be, rel_jordan

# ================= 铝 (验证) =================
lam = AL.lam
mats_al = assemble_sagittal(lam + 2, lam, lam + 2, 1.0, N)
al = certify("Al", mats_al, 0.79, (2.6, 3.1), known_omdd=1.208642)
fx_al, cg_al, so_al, P0_al = flux_and_cg(al, lam + 2, lam, 1.0)
cj_al, be_al, rj_al = bordered_cond(al)
with RESULTS_FILE.open(encoding="utf-8") as handle:
    ref = json.load(handle)
print("=========== 铝 (验证已知值) ===========")
print(f"Om0={al['Om0']:.9f} (参考 {ref['Omega0']:.9f})  xi0={al['xi0']:.9f}")
print(f"omega''(q公式) = {al['omdd']:.6f}   参考 1.208642   偏差 {abs(al['omdd']-1.208642):.2e}")
print(f"C_op={al['C_op']:.6f}  C_fit={al['C_fit']:.6f}  曲率恒等式 C_fit^2*w''/2-1 = {al['curv_id']:.2e}")
print(f"Puiseux指数(QEP拟合) = {al['expo']:.4f}")
print(f"monodromy交换误差 = {al['mono_err']:.2e}")
print(f"能流恒等式(相对) = {fx_al:.2e}   c_g公式vsFD = {cg_al:.2e}")
print(f"归一化q(非退化度) = {al['qhat']:.3e}")
print(f"sv_min={al['sv_min']:.2e}  sv_next={al['sv_next']:.2e}  核间隙(次小/最大)={al['kernel_gap']:.2e}")
print(f"cond(J_bordered)={cj_al:.2e}  backward_err={be_al:.2e}  相对Jordan残差={rj_al:.2e}")

# ================= 硅 [100] / [110] =================
C11, C12, C44 = 165.7e9, 63.9e9, 79.6e9
cT = np.sqrt(C44/2329.0)
axes = [("Si100", C11/C44), ("Si110", (C11 + C12 + 2*C44)/(2*C44))]
results = {"Al": dict(omdd=al['omdd'], C_fit=al['C_fit'], curv_id=al['curv_id'],
                      expo=al['expo'], mono=al['mono_err'], flux=fx_al, cg=cg_al,
                      qhat=al['qhat'], sv=(al['sv_min'], al['sv_next']),
                      condJ=cj_al, be=be_al, rj=rj_al,
                      Om0=al['Om0'], xi0=al['xi0'])}
for name, c11n in axes:
    mats_si = assemble_sagittal(c11n, C12/C44, C11/C44, 1.0, N)
    cut = np.sqrt(c11n)*np.pi/2
    si = certify(name, mats_si, 0.86, (1.7, cut + 0.55))
    fx, cg, so, P0 = flux_and_cg(si, c11n, C12/C44, 1.0)
    cj, be, rj = bordered_cond(si)
    fd = si['Om0']*cT/np.pi/1e3
    print(f"\n=========== {name} ===========")
    print(f"Om0={si['Om0']:.8f}  xi0={si['xi0']:.8f}  f·d={fd:.4f} MHz·mm")
    print(f"omega''(q公式) = {si['omdd']:.6f}")
    print(f"C_op={si['C_op']:.6f}  C_fit={si['C_fit']:.6f}  曲率恒等式 = {si['curv_id']:.2e}")
    print(f"Puiseux指数 = {si['expo']:.4f}")
    print(f"monodromy交换误差 = {si['mono_err']:.2e}")
    print(f"能流恒等式(相对) = {fx:.2e}   c_g公式vsFD = {cg:.2e}")
    print(f"归一化q = {si['qhat']:.3e}   自正交(变分,EP处) = {so:.2e}")
    print(f"sv_min={si['sv_min']:.2e}  sv_next={si['sv_next']:.2e}  核间隙={si['kernel_gap']:.2e}")
    print(f"cond(J)={cj:.2e}  backward_err={be:.2e}  相对Jordan残差={rj:.2e}")
    results[name] = dict(omdd=si['omdd'], C_fit=si['C_fit'], curv_id=si['curv_id'],
                         expo=si['expo'], mono=si['mono_err'], flux=fx, cg=cg,
                         qhat=si['qhat'], sv=(si['sv_min'], si['sv_next']),
                         condJ=cj, be=be, rj=rj, Om0=si['Om0'], xi0=si['xi0'],
                         selforth_var=so)

silicon_cert_file = OUTPUT_DIR / "silicon_cert.json"
with silicon_cert_file.open("w", encoding="utf-8") as handle:
    json.dump({k: {kk: (list(vv) if isinstance(vv, tuple) else vv)
                   for kk, vv in v.items()} for k, v in results.items()},
              handle, indent=1)
print(f"\n[SAVED] {silicon_cert_file}")

# ============ 附加: 硅 N=80 参考位置误差(替代无标量层的行) ============
print("\n=========== 硅 N=80 参考位置误差 ===========")
for name, c11n in axes:
    m80 = assemble_sagittal(c11n, C12/C44, C11/C44, 1.0, 80)
    n80 = m80[4]
    cut = np.sqrt(c11n)*np.pi/2
    br80 = sym_branch_Omegas(m80, 0.86, window=(1.7, cut + 0.55))
    r80 = zgv_newton(m80, br80[0][0], 0.86,
                     u=br80[0][1][:2*n80]/norm(br80[0][1][:2*n80]))
    err = abs(r80["Omega0"].real - results[name]["Om0"]) + \
          abs(r80["xi0"].real - results[name]["xi0"])
    results[name]["pos_err_N80"] = float(err)
    print(f"{name}: |dOm|+|dxi| (N=48 vs N=80) = {err:.2e}")

with silicon_cert_file.open("w", encoding="utf-8") as handle:
    json.dump({k: {kk: (list(vv) if isinstance(vv, tuple) else vv)
                   for kk, vv in v.items()} for k, v in results.items()},
              handle, indent=1)
print(f"[SAVED] {silicon_cert_file} (含 pos_err_N80)")
