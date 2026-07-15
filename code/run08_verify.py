# -*- coding: utf-8 -*-
"""run08: 人工核验的数值配套 —— 四项独立恒等式检验(全部在"变分/加权"层面, 与配点矩阵无关):
  (V1) 能流恒等式常数: P / <u,T'u> = Omega/4   (在常规点, 非ZGV, 两个不同 xi)
  (V2) 群速度公式:     c_g = <u,T'u> / (2 Omega <u,Mu>)  对分支有限差分
  (V3) Puiseux系数:    C = sqrt(2/omega'')  对 run01 存档数值交叉核验
  (V4) ZGV点:          归一化 <u0,T'u0> ≈ 0
变分形式(独立推导, 见核验报告):
  <u,G2 u> = ∫ c11|ux|^2 + c55|uz|^2
  <u,G1 u> = -2∫ [ c13 Im(ux conj(uz')) + c55 Im(uz conj(ux')) ]
  P = (Om/2)∫ [ xi(c11|ux|^2+c55|uz|^2) + c13 Im(uz' conj(ux)) + c55 Im(ux' conj(uz)) ]
"""
import json, numpy as np
from aniso_core import cheb, assemble_sagittal, sym_branch_Omegas, zgv_newton
from lamb_core import AL
from project_paths import OUTPUT_DIR, RESULTS_FILE, ensure_output_dirs

ensure_output_dirs()

def clencurt(N):
    """Clenshaw–Curtis 权重, 对应 Chebyshev–Gauss–Lobatto 点 x_j=cos(j pi/N)。"""
    theta = np.pi*np.arange(N+1)/N
    w = np.zeros(N+1); v = np.ones(N-1)
    for k in range(1, N//2 + 1):
        v -= 2.0/(4*k*k - 1)*np.cos(2*k*theta[1:N]) if k < N/2 else \
             1.0/(4*k*k - 1)*np.cos(2*k*theta[1:N])
    w[1:N] = 2.0*v/N
    w[0] = w[N] = 1.0/(N*N - 1) if N % 2 == 0 else 1.0/(N*N)
    return w

lam = AL.lam
c11 = c33 = lam + 2.0; c13 = lam; c55 = 1.0
N = 48
mats = assemble_sagittal(c11, c13, c33, c55, N)
n = mats[4]
D, zg = cheb(N)
w = clencurt(N)
out = {}

def forms(u, xi, Om):
    ux, uz = u[:n], u[n:2*n]
    uxp, uzp = D @ ux, D @ uz
    I2 = np.sum(w*(c11*np.abs(ux)**2 + c55*np.abs(uz)**2))
    I1 = -2.0*np.sum(w*(c13*np.imag(ux*np.conj(uzp)) + c55*np.imag(uz*np.conj(uxp))))
    uTpu = I1 + 2*xi*I2
    P = (Om/2.0)*np.sum(w*(xi*(c11*np.abs(ux)**2 + c55*np.abs(uz)**2)
                           + c13*np.imag(uzp*np.conj(ux))
                           + c55*np.imag(uxp*np.conj(uz))))
    uMu = np.sum(w*(np.abs(ux)**2 + np.abs(uz)**2))
    return uTpu, P, uMu

def S1_at(xi):
    br = sym_branch_Omegas(mats, xi, window=(2.6, 3.2))
    return br[0][0], br[0][1][:2*n]

# (V1)+(V2): 两个常规点
v1, v2 = [], []
for xi in (0.55, 1.00):
    Om, u = S1_at(xi)
    uTpu, P, uMu = forms(u, xi, Om)
    ratio = P/uTpu
    v1.append(abs(ratio*4/Om - 1.0))
    h = 1e-4
    cg_fd = (S1_at(xi + h)[0] - S1_at(xi - h)[0])/(2*h)
    cg_form = uTpu/(2*Om*uMu)
    v2.append(abs(cg_fd - cg_form)/abs(cg_fd))
    print(f"[V1] xi={xi:.2f}: P/<u,T'u> = {ratio:.12f}, Omega/4 = {Om/4:.12f}, "
          f"相对偏差 {v1[-1]:.2e}")
    print(f"[V2] xi={xi:.2f}: c_g(公式)={cg_form:.10f}, c_g(差分)={cg_fd:.10f}, "
          f"相对偏差 {v2[-1]:.2e}")
out["V1_flux_constant_relerr"] = [float(x) for x in v1]
out["V2_cg_formula_relerr"] = [float(x) for x in v2]

# (V3): Puiseux 系数 C = sqrt(2/omega'') —— 对 run01 存档交叉核验
with RESULTS_FILE.open(encoding="utf-8") as handle:
    res = json.load(handle)
C_stored, wpp_stored = complex(*res["C"]).real, res["omega_pp"]
v3 = abs(C_stored**2*wpp_stored/2.0 - 1.0)
out["V3_C_vs_omegapp_relerr"] = float(v3)
print(f"[V3] C^2·ω''/2 = {C_stored**2*wpp_stored/2.0:.10f} (应=1), 偏差 {v3:.2e}")

# (V4): ZGV 点自正交(变分层面, 与配点SVD证书独立)
br = sym_branch_Omegas(mats, 0.79, window=(2.6, 3.1))
r = zgv_newton(mats, br[0][0], 0.79, u=br[0][1][:2*n]/np.linalg.norm(br[0][1][:2*n]))
Om0, xi0 = r["Omega0"].real, r["xi0"].real
uTpu0, P0, uMu0 = forms(r["u0"], xi0, Om0)
scale = 2*xi0*np.sum(w*(c11*np.abs(r["u0"][:n])**2 + c55*np.abs(r["u0"][n:2*n])**2))
v4 = abs(uTpu0)/scale
out["V4_selforth_variational"] = float(v4)
print(f"[V4] ZGV点 |<u0,T'u0>|/scale = {v4:.2e} (常规点该量为 O(1))")

out["PASS_verify"] = bool(max(v1) < 1e-8 and max(v2) < 1e-5 and v3 < 1e-6 and v4 < 1e-8)
with (OUTPUT_DIR / "results_08.json").open("w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2, ensure_ascii=False)
print(f"[PASS_verify] {out['PASS_verify']}")
