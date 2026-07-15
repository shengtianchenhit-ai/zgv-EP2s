# -*- coding: utf-8 -*-
"""run01: 定位 ZGV + Puiseux 标度验证并保存图像与完整结果。"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lamb_core import AL, locate_zgv, newton_xi, D_S
from project_paths import OUTPUT_DIR, RESULTS_FILE, ensure_output_dirs

ensure_output_dirs()

out = {}
z = locate_zgv(AL)
out.update({k: (v if not isinstance(v, complex) else [v.real, v.imag]) for k, v in z.items()})
Om0, xi0, C, wpp = z["Omega0"], z["xi0"], z["C"].real, z["omega_pp"]

# --- Puiseux 验证: Omega>Omega0 侧的两个实根 vs xi0 ± C sqrt(dOm) ---
dOms = np.logspace(-6, -2, 25)
err_plus, err_minus, sp, sm = [], [], [], []
for d in dOms:
    Om = Om0 + d
    xp = newton_xi(Om, xi0 + C*np.sqrt(d), )
    xm = newton_xi(Om, xi0 - C*np.sqrt(d), )
    sp.append(xp.real - xi0); sm.append(xi0 - xm.real)
    err_plus.append(abs(xp.real - (xi0 + C*np.sqrt(d))))
    err_minus.append(abs(xm.real - (xi0 - C*np.sqrt(d))))
sp, sm = np.array(sp), np.array(sm)
err_plus, err_minus = np.array(err_plus), np.array(err_minus)

# 分裂应 ~ C sqrt(dOm) (斜率 1/2), 误差应 ~ dOm^1 (下一阶)
pfit = np.polyfit(np.log10(dOms), np.log10(sp), 1)[0]
efit = np.polyfit(np.log10(dOms[5:]), np.log10(err_plus[5:] + 1e-300), 1)[0]
out["puiseux_split_slope"] = float(pfit)       # 期望 0.5
out["puiseux_error_slope"] = float(efit)       # 期望 ~1.0
out["PASS_puiseux"] = bool(abs(pfit - 0.5) < 0.02)
print(f"[Puiseux] 分裂标度斜率 = {pfit:.4f} (期望0.5)  下一阶误差斜率 = {efit:.3f} (期望≈1)")

# 曲率交叉验证: omega'' 也可由分裂反推: dOm = 0.5*wpp*(dxi)^2
wpp_from_split = 2*dOms/ (0.5*(sp+sm))**2
out["omega_pp_crosscheck_relerr"] = float(abs(wpp_from_split[-1] - wpp)/wpp)
print(f"[曲率] omega''={wpp:.6f}, 由分裂反推={wpp_from_split[-1]:.6f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].loglog(dOms, sp, "o", label=r"$\xi_+-\xi_0$ (数值)")
ax[0].loglog(dOms, sm, "s", ms=4, label=r"$\xi_0-\xi_-$ (数值)")
ax[0].loglog(dOms, C*np.sqrt(dOms), "k-", lw=1, label=r"$C\sqrt{\Delta\Omega}$ (Puiseux)")
ax[0].set_xlabel(r"$\Delta\Omega=\Omega-\Omega_0$"); ax[0].set_ylabel("波数分裂")
ax[0].legend(fontsize=8); ax[0].set_title(f"平方根分裂律  斜率={pfit:.3f}")
ax[1].loglog(dOms, err_plus, "o", label="+支误差"); ax[1].loglog(dOms, err_minus, "s", ms=4, label="−支误差")
ax[1].loglog(dOms, dOms*err_plus[-1]/dOms[-1], "k--", lw=1, label=r"$\propto\Delta\Omega^{1}$")
ax[1].set_xlabel(r"$\Delta\Omega$"); ax[1].set_ylabel("Puiseux一阶预测误差"); ax[1].legend(fontsize=8)
ax[1].set_title("误差为下一阶 → 展开正确")
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'DejaVu Sans']
plt.tight_layout(); plt.savefig(OUTPUT_DIR / "fig2_puiseux.png", dpi=160)
with RESULTS_FILE.open("w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2, ensure_ascii=False)
results_01_file = OUTPUT_DIR / "results_01.json"
with results_01_file.open("w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2, ensure_ascii=False)
print(f"[OK] {OUTPUT_DIR / 'fig2_puiseux.png'} / {RESULTS_FILE} / {results_01_file} 已生成")
