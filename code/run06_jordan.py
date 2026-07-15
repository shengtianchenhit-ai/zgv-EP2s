# -*- coding: utf-8 -*-
"""run06: Jordan 伴生解显式构造(铝, 对标解析值)。
带边牛顿同时给出 (Omega0, xi0) 与 Jordan 链 (u0, u1);
验证 Tassoulas–Akylas (JAM 1984) 的线性增长模 (u1 + x u0) e^{i xi0 x} 满足场方程。"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from aniso_core import assemble_sagittal, zgv_newton, sym_branch_Omegas
from lamb_core import AL, locate_zgv
from project_paths import OUTPUT_DIR, ensure_output_dirs

ensure_output_dirs()

out = {}
# 铝 = 各向同性退化: c11=c33=lam+2, c13=lam, c55=1
lam = AL.lam
mats = assemble_sagittal(c11=lam+2, c13=lam, c33=lam+2, c55=1.0, N=48)
n = mats[4]; zg = mats[5]

# 种子: 对称族分支扫描
xis = np.linspace(0.5, 1.2, 15)
best = (np.inf, None, None)
for x in xis:
    br = sym_branch_Omegas(mats, x, window=(2.6, 3.1))
    if br and br[0][0] < best[0]:
        best = (br[0][0], x, br[0][1])
Om_g, xi_g, u_g = best[0], best[1], best[2][: 2*n]

r = zgv_newton(mats, Om_g, xi_g, u=u_g/np.linalg.norm(u_g))
Om0, xi0 = r["Omega0"], r["xi0"]

# 对标解析值(lamb_core 60位牛顿)
za = locate_zgv(AL, verbose=False)
err_O = abs(Om0.real - za["Omega0"])/za["Omega0"]
err_x = abs(xi0.real - za["xi0"])/za["xi0"]
out.update(dict(Omega0_safe=Om0.real, xi0_safe=xi0.real,
                relerr_vs_analytic_Omega=float(err_O), relerr_vs_analytic_xi=float(err_x),
                lossless_reality=float(abs(Om0.imag) + abs(xi0.imag)),
                res_mode=float(r["res_mode"]), res_jordan=float(r["res_jordan"]),
                smin_ratio=float(r["smin_ratio"]), q_selforth=float(r["q_selforth"]),
                newton_iters=int(r["iters"])))
print(f"[带边牛顿] Omega0={Om0.real:.10f} (解析 {za['Omega0']:.10f}, 相对误差 {err_O:.2e})")
print(f"           xi0   ={xi0.real:.10f} (解析 {za['xi0']:.10f}, 相对误差 {err_x:.2e})")
print(f"           实性残余 |Im| = {out['lossless_reality']:.2e} (无耗 ⇒ 应≈0)")
print(f"[Jordan]   模态残差={r['res_mode']:.2e}, 链残差 ||L u1 + L' u0||/||L' u0||={r['res_jordan']:.2e}")
print(f"[证书]     s_min/s_max={r['smin_ratio']:.2e}, 自正交量={r['q_selforth']:.2e}")

# 线性增长模演示: U(x) = (u1 + x u0) e^{i xi0 x}
u0, u1 = r["u0"], r["u1"]
xs = np.linspace(0, 60, 400)
growth = np.array([np.linalg.norm(u1 + x*u0) for x in xs])
lin_asym = np.abs(xs)*np.linalg.norm(u0)
out["growth_linearity_relerr"] = float(abs(growth[-1] - lin_asym[-1])/lin_asym[-1])
out["PASS_jordan"] = bool(err_O < 1e-7 and err_x < 1e-7 and r["res_mode"] < 1e-9
                          and r["res_jordan"] < 1e-9 and r["q_selforth"] < 1e-6
                          and out["lossless_reality"] < 1e-8)

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
ux, uz = u0[:n], u0[n:2*n]
ph = np.exp(-1j*np.angle(ux[np.argmax(np.abs(ux))]))
ax[0].plot((ph*ux).real, zg, '-', color='C3', label=r'Re $u_x$ (偶)')
ax[0].plot((ph*uz).imag, zg, '-', color='C0', label=r'Im $u_z$ (奇)')
ax[0].set_xlabel("模态位移 (归一)"); ax[0].set_ylabel("z/h")
ax[0].set_title("(a) ZGV模态 $u_0(z)$ (S$_1$S$_2$, 铝)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[1].plot(xs, growth, color='C2', lw=2, label=r'$\|u_1 + x\,u_0\|$ (带边牛顿输出)')
ax[1].plot(xs, lin_asym, 'k--', lw=1, label=r'线性渐近 $x\,\|u_0\|$')
ax[1].set_xlabel("传播距离 x/h"); ax[1].set_ylabel("伴生解幅值")
ax[1].set_title("(b) Tassoulas–Akylas 线性增长模 (Jordan 链构造证据)")
ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUTPUT_DIR / "fig6_jordan.png", dpi=160)
results_file = OUTPUT_DIR / "results_06.json"
with results_file.open("w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2, ensure_ascii=False)
print(f"[OK] {OUTPUT_DIR / 'fig6_jordan.png'} / {results_file} 已生成")
