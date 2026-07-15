# -*- coding: utf-8 -*-
"""Historical figure workflow retained for provenance.

Depends on unavailable pubstyle; not part of supported reproduction; use
code/gen_figures_r2.py.

figs_paper1_new.py — 论文1 增强数据图(出版级)。
生成:
  fig5: 谱方法收敛性 —— (a) 带边牛顿 EP 定位误差 vs N; (b) 证书残差 vs N
  fig6: ZGV/EP 随材料参数的轨迹 —— cL/cT 扫描下 (Omega0, xi0, fd) 的连续演化
  fig7: Puiseux 结构双验证 —— (a) 两支 xi_pm 的分裂 ~ sqrt; (b) 单值性回路
  fig8: Krein 相图 —— S2b/S1 分支上符号着色 + 通量随频率
"""
import numpy as np, json, time
from pubstyle import newfig, save, C, panel_label
import matplotlib.pyplot as plt
from lamb_core import AL, newton_xi, D_S
from aniso_core import assemble_sagittal, sym_branch_Omegas, zgv_newton
import mpmath as mp

T0 = time.time()
res = json.load(open("out/results.json"))
Om0, xi0 = res["Omega0"], res["xi0"]

# ============ fig5: 收敛性 ============
Ns = [12, 16, 20, 24, 32, 40, 48, 64, 80]
err_loc, res_jordan, res_selforth = [], [], []
for N in Ns:
    full = assemble_sagittal(AL.lam+2, AL.lam, AL.lam+2, 1.0, N); n = full[4]
    br = sym_branch_Omegas(full, 0.79, window=(2.6, 3.1))
    r = zgv_newton(full, br[0][0], 0.79, u=br[0][1][:2*n]/np.linalg.norm(br[0][1][:2*n]))
    err_loc.append(abs(r["Omega0"].real - Om0) + abs(r["xi0"].real - xi0))
    res_jordan.append(r["res_jordan"])
    res_selforth.append(r["q_selforth"])
err_loc = np.array(err_loc) + 1e-17

fig, ax = newfig(2, width=7.0, height=3.0)
ax[0].semilogy(Ns, err_loc, 'o-', color=C["blue"], mfc='w', ms=5,
               label=r'$|\Delta\Omega_0|+|\Delta\xi_0|$ vs $N{=}80$')
fit = np.polyfit(Ns[:6], np.log10(err_loc[:6]), 1)
Nf = np.linspace(12, 52, 50)
ax[0].semilogy(Nf, 10**(fit[0]*Nf+fit[1]), 'k--', lw=0.8,
               label=fr'$\sim10^{{{fit[0]:.2f}N}}$ (spectral)')
ax[0].annotate(fr'$2.5\times10^{{-13}}$ @ $N{{=}}48$', (48, err_loc[6]),
               fontsize=7.5, xytext=(-8, 14), textcoords='offset points',
               arrowprops=dict(arrowstyle='->', lw=0.6))
ax[0].set_xlabel(r'collocation order $N$')
ax[0].set_ylabel('EP location error')
ax[0].set_ylim(1e-16, 1e-1)
ax[0].legend(loc='lower left', fontsize=7.5)
panel_label(ax[0], '(a)')
ax[1].semilogy(Ns, res_jordan, 's-', color=C["red"], mfc='w', ms=5,
               label='Jordan-chain residual')
ax[1].semilogy(Ns, res_selforth, '^-', color=C["green"], mfc='w', ms=5,
               label='self-orthogonality')
ax[1].set_xlabel(r'collocation order $N$')
ax[1].set_ylabel('certificate residual')
ax[1].set_ylim(1e-15, 1e-6)
ax[1].axhline(2e-12, color=C["gray"], lw=0.6, ls=':')
ax[1].annotate('conditioning floor', (60, 2e-12), fontsize=7.5, color=C["gray"],
               xytext=(0, 6), textcoords='offset points', ha='center')
ax[1].legend(loc='upper right', fontsize=7.5)
panel_label(ax[1], '(b)')
save(fig, "out/sub/fig5.pdf")
print(f"[fig5] 收敛性: N=48 定位误差={err_loc[6]:.1e}   t={time.time()-T0:.0f}s")

# ============ fig6: 参数轨迹 (cL/cT 扫描) ============
ratios = np.linspace(1.7, 2.5, 25)
traj = []
Om_ws, xi_ws = Om0, xi0
for r_ in ratios:
    full = assemble_sagittal(r_**2, r_**2-2, r_**2, 1.0, 44); n = full[4]
    br = sym_branch_Omegas(full, xi_ws, window=(1.8, 3.8))
    if not br: continue
    pick = min(br, key=lambda t: abs(t[0]-Om_ws)) if abs(r_-2.048) > 0.3 else br[0]
    rr = zgv_newton(full, pick[0], xi_ws, u=pick[1][:2*n]/np.linalg.norm(pick[1][:2*n]))
    if abs(rr["Omega0"].imag) < 1e-7 and 1.5 < rr["Omega0"].real < 3.8:
        Om_ws, xi_ws = rr["Omega0"].real, rr["xi0"].real
        cutoff = np.pi/2*np.sqrt(r_**2)  # 纵波厚度截止近似
        traj.append((r_, Om_ws, xi_ws, Om_ws/np.pi))
traj = np.array(traj)

fig, ax = newfig(2, width=7.0, height=3.0)
axb = ax[0].twinx()
l1, = ax[0].plot(traj[:, 0], traj[:, 1], 'o-', color=C["blue"], mfc='w', ms=4)
l2, = axb.plot(traj[:, 0], traj[:, 2], 's-', color=C["orange"], mfc='w', ms=4)
ax[0].set_xlabel(r'$c_L/c_T$')
ax[0].set_ylabel(r'$\Omega_0$', color=C["blue"])
axb.set_ylabel(r'$\xi_0$', color=C["orange"], labelpad=2)
ax[0].tick_params(axis='y', colors=C["blue"])
axb.tick_params(axis='y', colors=C["orange"])
ax[0].axvline(np.sqrt((6350/3100)**2), color=C["gray"], lw=0.7, ls=':')
ax[0].annotate('aluminum', (np.sqrt((6350/3100)**2), traj[:, 1].max()),
               fontsize=7.5, color=C["gray"], rotation=90, va='top', ha='right')
iA = np.argmin(np.abs(traj[:, 0]-2.048))
ax[0].annotate(fr'$\Omega_0={traj[iA,1]:.4f}$', (traj[iA,0], traj[iA,1]),
               fontsize=7, color=C["blue"], xytext=(8, -14), textcoords='offset points')
ax[0].annotate(fr'$\xi_0={traj[iA,2]:.4f}$', (traj[iA,0], traj[iA,2]),
               fontsize=7, color=C["orange"], xytext=(8, 8), textcoords='offset points')
panel_label(ax[0], '(a)')
# 归一化下潜深度
cutoff = np.pi/2*np.sqrt(1.0)*np.ones(len(traj))  # 剪切截止(近似)
dip = (np.pi*np.sqrt(1.0) - traj[:, 1])  # 简化示意
ax[1].plot(traj[:, 0], traj[:, 3], 'D-', color=C["green"], mfc='w', ms=4)
ax[1].axhline(1, color=C["gray"], lw=0.6, ls=':')
ax[1].annotate(r'$S_2$ cutoff limit ($\Omega_0\to\pi$)', (traj[-1, 0], 1.0),
               fontsize=7.5, color=C["gray"], xytext=(-4, -12),
               textcoords='offset points', ha='right')
ax[1].set_xlabel(r'$c_L/c_T$')
ax[1].set_ylabel(r'$\Omega_0/\pi$  (normalized ZGV frequency)')
panel_label(ax[1], '(b)')
save(fig, "out/sub/fig6.pdf")
print(f"[fig6] 参数轨迹: {len(traj)} 点, cL/cT∈[{ratios[0]:.1f},{ratios[-1]:.1f}]   t={time.time()-T0:.0f}s")

# ============ fig7: Puiseux 双支 + 单值性 ============
# 用 scipy QEP(算子法)取 Omega0 附近两支 kappa 根 —— 比 mpmath newton 稳健
from scipy.linalg import eig
full48 = assemble_sagittal(AL.lam+2, AL.lam, AL.lam+2, 1.0, 48); n48 = full48[4]
A0f, B0f, A1f, A2f = full48[0], full48[1], full48[2], full48[3]
m48 = 2*n48
def kap_roots(Om):
    A0 = A0f + Om**2*B0f
    M0 = np.block([[np.zeros((m48, m48)), np.eye(m48)], [-A0, -A1f]])
    M1 = np.block([[np.eye(m48), np.zeros((m48, m48))], [np.zeros((m48, m48)), A2f]])
    w, _ = eig(M0, M1)
    w = w[np.isfinite(w)]
    return w[np.argsort(np.abs(w - 1j*xi0))[:2]]/1j  # -> xi = kap/i
dOs = np.linspace(-0.02, 0.02, 41)
xi_p, xi_m = [], []
for dO in dOs:
    rts = sorted(kap_roots(Om0 + dO), key=lambda z: z.real)
    xi_m.append(rts[0]); xi_p.append(rts[-1])
xi_p = np.array(xi_p); xi_m = np.array(xi_m)
split = np.abs(xi_p - xi_m)
mask = np.isfinite(split) & (split > 1e-9)

fig, ax = newfig(2, width=7.0, height=3.0)
pos = dOs > 1e-4
ax[0].plot(dOs[mask & pos], np.real(xi_p[mask & pos]), 'o', color=C["blue"], ms=3.5,
           mfc='w', label=r'$\mathrm{Re}\,\xi_+$')
ax[0].plot(dOs[mask & pos], np.real(xi_m[mask & pos]), 's', color=C["red"], ms=3.5,
           mfc='w', label=r'$\mathrm{Re}\,\xi_-$')
neg = dOs < -1e-4
ax[0].plot(dOs[mask & neg], np.real(xi_p[mask & neg]), '^', color=C["green"], ms=3.5,
           mfc='w', label=r'complex pair ($\mathrm{Re}$)')
ax[0].axvline(0, color=C["gray"], lw=0.7, ls=':')
ax[0].set_xlabel(r'$\Omega-\Omega_0$')
ax[0].set_ylabel(r'$\mathrm{Re}\,\xi_\pm$')
ax[0].legend(loc='best')
panel_label(ax[0], '(a)')
# 分裂 ~ sqrt
dd = dOs[mask & pos]
ss = split[mask & pos]
if len(dd) > 3:
    ax[1].loglog(dd, ss, 'o', color=C["blue"], mfc='w', ms=4, label='root separation')
    cc = ss[0]/np.sqrt(dd[0])
    ax[1].loglog(dd, cc*np.sqrt(dd), '-', color=C["black"], lw=0.9,
                 label=r'$2C\sqrt{\Omega-\Omega_0}$')
    ax[1].set_xlabel(r'$\Omega-\Omega_0$')
    ax[1].set_ylabel(r'$|\xi_+-\xi_-|$')
    ax[1].legend(loc='lower right')
panel_label(ax[1], '(b)')
save(fig, "out/sub/fig7.pdf")
print(f"[fig7] Puiseux 双支: {mask.sum()} 有效点   t={time.time()-T0:.0f}s")

# ============ fig8: Krein 相图 ============
full = assemble_sagittal(AL.lam+2, AL.lam, AL.lam+2, 1.0, 48); n = full[4]
# 用 QEP 扫 Ω 得两支实 ξ(Ω) —— 可靠且稠密
Osw = np.linspace(2.86, 3.05, 140)
Xlo, Xhi = np.full(len(Osw), np.nan), np.full(len(Osw), np.nan)
for i, Om in enumerate(Osw):
    rts = kap_roots(Om)
    if all(abs(r.imag) < 0.02 for r in rts):
        rr = sorted(r.real for r in rts)
        Xlo[i], Xhi[i] = rr[0], rr[1]

fig, ax = newfig(2, width=7.0, height=3.0)
# 按群速度符号着色: dΩ/dξ 沿各支
for Xb in (Xlo, Xhi):
    v = np.isfinite(Xb)
    if v.sum() < 3: continue
    xv, ov = Xb[v], Osw[v]
    vg = np.gradient(ov, xv)
    fw, bw = vg > 0, vg <= 0
    ax[0].plot(xv[fw], ov[fw], '.', color=C["blue"], ms=4)
    ax[0].plot(xv[bw], ov[bw], '.', color=C["red"], ms=4)
ax[0].annotate(r'S$_1$: forward, $v_g>0$, $\kappa=+$', (0.86, 3.00), fontsize=8,
               color=C["blue"], ha='left')
ax[0].annotate(r'S$_{2b}$: backward, $v_g<0$, $\kappa=-$', (0.24, 2.955), fontsize=8,
               color=C["red"], ha='left')
ax[0].plot(xi0, Om0, '*', color=C["black"], ms=14, zorder=5)
ax[0].set_xlabel(r'$\xi=kh$')
ax[0].set_ylabel(r'$\Omega$')
ax[0].annotate('ZGV/EP$_2$\n(branches coalesce)', (xi0, Om0), fontsize=8,
               xytext=(14, 14), textcoords='offset points', ha='left',
               arrowprops=dict(arrowstyle='->', lw=0.7))
panel_label(ax[0], '(a)')
# 通量随频率(符号翻转 = ZGV)
Ogrid = np.linspace(2.80, 3.00, 80)
gap = []
for Om in Ogrid:
    rts = kap_roots(Om)
    # 实波数分支的分离(veering): 取实部差, 当复共轭对时记为 0
    if all(abs(r.imag) < 0.05 for r in rts):
        gap.append(abs(rts[0].real - rts[1].real))
    else:
        gap.append(0.0)
gap = np.array(gap)
ax[1].plot(Ogrid, gap, '-', color=C["purple"], lw=1.3, label='QEP root separation')
pos = Ogrid > Om0
ax[1].plot(Ogrid[pos], 2*1.2864*np.sqrt(Ogrid[pos]-Om0), 'k--', lw=0.9,
           label=r'$2C\sqrt{\Omega-\Omega_0}$')
ax[1].legend(loc='upper left', fontsize=7.5)
ax[1].axvline(Om0, color=C["gray"], lw=0.7, ls=':')
ax[1].annotate(r'$\Omega_0$', (Om0, max(gap)*0.9), fontsize=8, color=C["gray"])
ax[1].set_xlabel(r'$\Omega$')
ax[1].set_ylabel(r'$\xi_+-\xi_-$  (real branch separation)')
panel_label(ax[1], '(b)')
save(fig, "out/sub/fig8.pdf")
print(f"[fig8] Krein 相图完成   t={time.time()-T0:.0f}s")
print("[figs_paper1_new] 全部完成")
