# -*- coding: utf-8 -*-
"""run04: 图4 —— 支点(色散极小)导致的代数衰减 t^{-1/2}; 四次接触(论文4预告) t^{-1/4}。"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from scipy.stats import linregress
from lamb_core import AL, locate_zgv, D_S, dD_dOm
from project_paths import OUTPUT_DIR, ensure_output_dirs

ensure_output_dirs()

z = locate_zgv(AL, verbose=False)
Om0, xi0, wpp = z["Omega0"], z["xi0"], z["omega_pp"]
out = {}

# ---- 沿真实 S1/S2b 分支求 Omega(xi): 由 ZGV 向两侧连续牛顿 ----
half = np.arange(0, 0.351, 0.0007)
def branch_from_center(sign):
    Os, O = [], Om0
    for i, dxi in enumerate(half):
        x = xi0 + sign*dxi
        O = O + (0.5*wpp*(2*i+1)*0.0007**2 if i else 0)   # 二次外推种子
        for _ in range(40):                                # 1D 牛顿 (变量 Omega)
            F = complex(D_S(O, x)); dF = complex(dD_dOm(O, x))
            st = F/dF; O = O - st.real
            if abs(st) < 1e-13: break
        Os.append(O)
    return np.array(Os)
O_right, O_left = branch_from_center(+1), branch_from_center(-1)
xis  = np.concatenate([(xi0 - half)[::-1], xi0 + half[1:]])
Omb  = np.concatenate([O_left[::-1], O_right[1:]])
# 分支质量自检: 与二次近似的偏差应平滑
out["branch_quadfit_relerr"] = float(np.max(np.abs(Omb - (Om0 + 0.5*wpp*(xis-xi0)**2))) / (0.5*wpp*0.35**2))

# ---- 谱合成: u(t) = ∫ W(xi) e^{-i Omega(xi) t} dxi, 包络 = |u| ----
W = np.exp(-((xis - xi0)/0.11)**2)
t = np.arange(1.0, 60001.0, 2.0)
u = (W[:, None] * np.exp(-1j*np.outer(Omb, t))).sum(0) * (xis[1]-xis[0])
env = np.abs(u)
m = (t > 400) & (t < 15000)
slope_quad = linregress(np.log10(t[m]), np.log10(env[m])).slope
out["decay_slope_quadratic"] = float(slope_quad)

# ---- 四次接触(合成): Omega4 = Om0 + beta*(xi-xi0)^4 ----
beta = 200.0*wpp  # 陡化四次接触使渐近区落入拟合窗; 收敛为慢渐近, 见斜率-窗口扫描
O4 = Om0 + beta*(xis - xi0)**4
u4 = (W[:, None] * np.exp(-1j*np.outer(O4, t))).sum(0) * (xis[1]-xis[0])
env4 = np.abs(u4)
m4 = (t > 8000) & (t < 55000)
slope_quart = linregress(np.log10(t[m4]), np.log10(env4[m4])).slope
out["decay_slope_quartic"] = float(slope_quart)
out["PASS_decay"] = bool(abs(slope_quad + 0.5) < 0.03 and abs(slope_quart + 0.25) < 0.015)
print(f"[衰减] 真实分支(二次极小): 斜率 = {slope_quad:.4f} (理论 -1/2)")
print(f"[衰减] 四次接触(合成):     斜率 = {slope_quart:.4f} (理论 -1/4)")
print(f"[分支] 与二次近似最大相对偏差 = {out['branch_quadfit_relerr']:.3f} (应为O(1)内的平滑量)")

fig, ax = plt.subplots(figsize=(6.2, 4.6))
ax.loglog(t, env, color='C3', label=f"真实S$_1$/S$_{{2b}}$分支: 斜率 {slope_quad:.3f}")
ax.loglog(t, env4, color='C0', label=f"四次接触(临界$\\nu$预览): 斜率 {slope_quart:.3f}")
ax.loglog(t[m], env[m][0]*(t[m]/t[m][0])**-0.5, 'k--', lw=1, label=r"$t^{-1/2}$")
ax.loglog(t[m4], env4[m4][0]*(t[m4]/t[m4][0])**-0.25, 'k:', lw=1, label=r"$t^{-1/4}$")
ax.set_xlabel(r"$t\,c_T/h$"); ax.set_ylabel("局部响应包络 |u|")
ax.set_title("支点谱奇异性 ⇒ 代数慢衰减(割线贡献取代极点)")
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUTPUT_DIR / "fig4_decay.png", dpi=160)
results_file = OUTPUT_DIR / "results_04.json"
with results_file.open("w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2, ensure_ascii=False)
print(f"[OK] {OUTPUT_DIR / 'fig4_decay.png'} / {results_file} 已生成")
