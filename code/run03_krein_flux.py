# -*- coding: utf-8 -*-
"""run03: 图3 —— Krein 符号(能流±→0) + 群速=能速自洽 + 特征向量重合度→1(亏损)。"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from lamb_core import AL, locate_zgv, newton_xi, power_flux_energy, bc_residual, mode_vector, branch_Omega_of_xi
from project_paths import OUTPUT_DIR, ensure_output_dirs

ensure_output_dirs()

z = locate_zgv(AL, verbose=False)
Om0, xi0, C, wpp = z["Omega0"], z["xi0"], z["C"].real, z["omega_pp"]
out = {}

dOms = np.logspace(-5, -1.2, 26)
P_R, P_L, ve_R, ve_L, ov = [], [], [], [], []
sR, sL = xi0 + C*np.sqrt(dOms[-1]), xi0 - C*np.sqrt(dOms[-1])
for d in dOms[::-1]:
    Om = Om0 + d
    xR = newton_xi(Om, xi0 + C*np.sqrt(d)).real   # 右支 = S1 (前向)
    xL = newton_xi(Om, xi0 - C*np.sqrt(d)).real   # 左支 = S2b (后向)
    PfR, ER, vR = power_flux_energy(Om, xR)
    PfL, EL, vL = power_flux_energy(Om, xL)
    P_R.append(PfR/ER); P_L.append(PfL/EL)        # 直接存能速(= 归一化能流)
    ve_R.append(vR); ve_L.append(vL)
    v1, v2 = mode_vector(Om, xR), mode_vector(Om, xL)
    ov.append(abs(np.vdot(v1, v2)))
P_R, P_L, ov = np.array(P_R)[::-1], np.array(P_L)[::-1], np.array(ov)[::-1]

# 群速(由分支 Omega(xi) 数值微分)与能速对比 —— 符号约定与理论自洽性的金标准
dxi = 1e-5
cg_R = [(branch_Omega_of_xi(newton_xi(Om0+d, xi0+C*np.sqrt(d)).real + dxi) -
         branch_Omega_of_xi(newton_xi(Om0+d, xi0+C*np.sqrt(d)).real - dxi)) / (2*dxi) for d in dOms[-6:]]
ve_R_tail = P_R[-6:]
out["ve_vs_cg_maxrelerr"] = float(np.max(np.abs((np.array(cg_R) - ve_R_tail)/np.array(cg_R))))

# 边界条件残差自检(模态场公式正确性)
out["bc_residual"] = float(max(bc_residual(Om0 + 1e-3, newton_xi(Om0+1e-3, xi0 + C*np.sqrt(1e-3)).real),
                               bc_residual(Om0 + 1e-3, newton_xi(Om0+1e-3, xi0 - C*np.sqrt(1e-3)).real)))

# Krein 符号与湮灭标度: ve ~ ±wpp*C*sqrt(dOm)
out["flux_sign_right"] = float(np.sign(P_R[-1]))   # 期望 +1 (前向)
out["flux_sign_left"]  = float(np.sign(P_L[-1]))   # 期望 -1 (后向)
sl_R = np.polyfit(np.log10(dOms), np.log10(np.abs(P_R)), 1)[0]
out["flux_vanish_slope"] = float(sl_R)             # 期望 0.5
out["overlap_at_min_dOm"] = float(ov[0])           # 期望 → 1 (特征向量重合)
out["PASS_krein"] = bool(P_R[-1] > 0 and P_L[-1] < 0 and abs(sl_R-0.5) < 0.03
                         and ov[0] > 0.999 and out["ve_vs_cg_maxrelerr"] < 1e-3
                         and out["bc_residual"] < 1e-9)
print(f"[Krein] 右支能速符号={out['flux_sign_right']:+.0f}, 左支={out['flux_sign_left']:+.0f}, |ve|~dOm^{sl_R:.3f}")
print(f"[自洽] max|ve-cg|/|cg| = {out['ve_vs_cg_maxrelerr']:.2e},  边界残差 = {out['bc_residual']:.2e}")
print(f"[亏损] dOm={dOms[0]:.1e} 处特征向量重合度 = {ov[0]:.8f} (→1)")

theo = wpp*C*np.sqrt(dOms)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3))
ax[0].loglog(dOms, np.abs(P_R), 'o', color='C3', label=r'S$_1$ (前向, $v_e>0$)')
ax[0].loglog(dOms, np.abs(P_L), 's', ms=4, color='C0', label=r'S$_{2b}$ (后向, $v_e<0$)')
ax[0].loglog(dOms, theo, 'k-', lw=1, label=r"理论 $\omega'' C\sqrt{\Delta\Omega}$")
ax[0].set_xlabel(r"$\Delta\Omega$"); ax[0].set_ylabel(r"$|v_e|=|P/E|$")
ax[0].set_title("(a) 异号Krein符号在ZGV处湮灭"); ax[0].legend(fontsize=8)
ax[1].semilogx(dOms, ov, 'o-', color='C2')
ax[1].set_xlabel(r"$\Delta\Omega$"); ax[1].set_ylabel(r"$|\langle\phi_{S1},\phi_{S2b}\rangle|$")
ax[1].set_ylim(0.9, 1.005); ax[1].set_title("(b) 特征向量重合 → 亏损简并(自正交)")
plt.tight_layout(); plt.savefig(OUTPUT_DIR / "fig3_krein.png", dpi=160)
results_file = OUTPUT_DIR / "results_03.json"
with results_file.open("w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2, ensure_ascii=False)
print(f"[OK] {OUTPUT_DIR / 'fig3_krein.png'} / {results_file} 已生成")
