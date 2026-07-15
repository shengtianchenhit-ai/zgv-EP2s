# -*- coding: utf-8 -*-
"""run02: 图1 —— (a) 实频扫过 ZGV 的波数碰撞(Krein 图像);(b) 复频绕支点一周的两叶互换(EP 单值性)。"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from lamb_core import AL, locate_zgv, newton_xi
from project_paths import OUTPUT_DIR, ensure_output_dirs

ensure_output_dirs()

z = locate_zgv(AL, verbose=False)
Om0, xi0, C = z["Omega0"], z["xi0"], z["C"].real
out = {}

# ---------- (a) 实轴碰撞: Omega 从下方扫到上方 ----------
dr = 0.04
# 上侧: 两实根; 下侧: 复共轭对。均用 Puiseux 播种 + 牛顿抛光, 由远及近连续追踪
Oms_up = Om0 + np.linspace(dr, 1e-7, 260)
Oms_dn = Om0 - np.linspace(dr, 1e-7, 260)
tr = {"up+": [], "up-": [], "dn+": [], "dn-": []}
s_up_p, s_up_m = xi0 + C*np.sqrt(dr), xi0 - C*np.sqrt(dr)
s_dn_p, s_dn_m = xi0 + 1j*C*np.sqrt(dr), xi0 - 1j*C*np.sqrt(dr)
for Om in Oms_up:
    s_up_p = newton_xi(Om, s_up_p); s_up_m = newton_xi(Om, s_up_m)
    tr["up+"].append(s_up_p); tr["up-"].append(s_up_m)
for Om in Oms_dn:
    s_dn_p = newton_xi(complex(Om), s_dn_p); s_dn_m = newton_xi(complex(Om), s_dn_m)
    tr["dn+"].append(s_dn_p); tr["dn-"].append(s_dn_m)
for k in tr: tr[k] = np.array(tr[k])
# 碰撞判据: 四条轨迹末端都逼近 xi0
coll_err = max(abs(tr[k][-1] - xi0) for k in tr)
out["collision_endpoint_err"] = float(coll_err)

# ---------- (b) 复 Omega 圆环绕支点: 单值性(两叶互换) ----------
rho, Nc = 0.02, 1440
th = np.linspace(0, 2*np.pi, Nc, endpoint=True)
k1 = newton_xi(Om0 + rho, xi0 + C*np.sqrt(rho))   # 起点: 实轴上方右根 (S1)
k2 = newton_xi(Om0 + rho, xi0 - C*np.sqrt(rho))   # 起点: 左根 (S2b)
K1, K2 = [k1], [k2]
for t in th[1:]:
    Om = Om0 + rho*np.exp(1j*t)
    k1 = newton_xi(Om, K1[-1]); k2 = newton_xi(Om, K2[-1])
    K1.append(k1); K2.append(k2)
K1, K2 = np.array(K1), np.array(K2)
swap_err = max(abs(K1[-1] - K2[0]), abs(K2[-1] - K1[0]))
noswap   = min(abs(K1[-1] - K1[0]), abs(K2[-1] - K2[0]))
out["monodromy_swap_err"] = float(swap_err)          # 应≈0: 一圈后两根互换
out["monodromy_selfreturn_dist"] = float(noswap)     # 应为 O(C*sqrt(rho)): 未回到自身
out["PASS_monodromy"] = bool(swap_err < 1e-9 and noswap > 1e-3)
print(f"[碰撞] 末端收敛误差 = {coll_err:.2e}")
print(f"[单值性] 绕一圈互换误差 = {swap_err:.2e} (应≈0), 自返距离 = {noswap:.3e} (应为O(√ρ))")

# ---------- 画图 ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
a = ax[0]
a.plot(tr["up+"].real, tr["up+"].imag, '-',  color='C3', lw=2, label=r'$\Omega>\Omega_0$: 实根对 (S$_1$前向 / S$_{2b}$后向)')
a.plot(tr["up-"].real, tr["up-"].imag, '-',  color='C3', lw=2)
a.plot(tr["dn+"].real, tr["dn+"].imag, '--', color='C0', lw=2, label=r'$\Omega<\Omega_0$: 复共轭衰逝对')
a.plot(tr["dn-"].real, tr["dn-"].imag, '--', color='C0', lw=2)
a.plot([xi0], [0], 'k*', ms=14, label=r'ZGV: 二重根 (EP$_2$)')
for k, dx, dy in [("up+", .012, 0), ("up-", -.02, 0), ("dn+", 0, .012), ("dn-", 0, -.016)]:
    p = tr[k][40]; a.annotate("", xy=(tr[k][80].real, tr[k][80].imag), xytext=(p.real, p.imag),
                              arrowprops=dict(arrowstyle="->", color='k', lw=1))
a.set_xlabel(r"Re $\xi$"); a.set_ylabel(r"Im $\xi$")
a.set_title("(a) Krein碰撞: 异号能流实根相遇后成对离轴")
a.legend(fontsize=8, loc='upper left'); a.grid(alpha=.3)

b = ax[1]
sc1 = b.scatter(K1.real, K1.imag, c=th, cmap='viridis', s=5)
b.scatter(K2.real, K2.imag, c=th, cmap='plasma', s=5)
b.plot([xi0], [0], 'k*', ms=14)
b.plot(K1[0].real, K1[0].imag, 'ko', mfc='none', ms=11); b.text(K1[0].real+.004, K1[0].imag, '根1起点')
b.plot(K2[0].real, K2[0].imag, 'ks', mfc='none', ms=11); b.text(K2[0].real+.004, K2[0].imag-0.004, '根2起点')
plt.colorbar(sc1, ax=b, label=r'环绕相位 $\arg(\Omega-\Omega_0)$')
b.set_xlabel(r"Re $\xi$"); b.set_ylabel(r"Im $\xi$")
b.set_title(r"(b) 复$\Omega$绕支点一周: 两叶互换 (平方根单值性)")
b.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUTPUT_DIR / "fig1_collision_monodromy.png", dpi=160)
results_file = OUTPUT_DIR / "results_02.json"
with results_file.open("w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2, ensure_ascii=False)
print(f"[OK] {OUTPUT_DIR / 'fig1_collision_monodromy.png'} / {results_file} 已生成")
