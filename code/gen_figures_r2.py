# -*- coding: utf-8 -*-
"""gen_figures_r2.py — 第二轮修订投稿图 Figure1..Figure5 统一生成.
格式意见: #2(1b裁切,随无标题解决) #3(w+xu0) #4(verification residual)
#5(u0^H在题注) #6(tau=+-1) #7(图4无注释) #12(1+7合并, 2+8合并).
风格: Liberation Serif + stix, 图例无边框, 无图内标题(JASA), 600dpi PNG + PDF.
"""
import numpy as np, pandas as pd, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.linalg import norm
from scipy.linalg import eig
from aniso_core import assemble_sagittal
from lamb_core import AL
from project_paths import (
    DATA_DIR,
    FIGURE_OUTPUT_DIR,
    OUTPUT_DATA_DIR,
    RESULTS_FILE,
    ensure_output_dirs,
)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Liberation Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False

ensure_output_dirs()

def rd(f):
    return pd.read_csv(DATA_DIR / f, comment="#")

# ================= Figure 1 (2x2): 旧1a+1b+7a+7b =================
d1a = rd("Figure1a_sqrt_collision.csv")
d1b = rd("Figure1b_monodromy_loop.csv")
d7a = rd("Figure7a_puiseux_two_branches.csv")

# (d) 扩范围重算: QEP 根分裂 1e-4..2e-2 (>2 decades)
lam = AL.lam
mats = assemble_sagittal(lam+2, lam, lam+2, 1.0, 44)
n = mats[4]; m = 2*n
with RESULTS_FILE.open(encoding="utf-8") as handle:
    res = json.load(handle)
Om0, xi0 = res["Omega0"], res["xi0"]
C = float(np.sqrt(2/1.208642))   # = 1.286371, 与表I一致
def kap_roots(Om):
    A0 = mats[0] + Om**2*mats[1]
    M0 = np.block([[np.zeros((m,m)), np.eye(m)], [-A0, -mats[2]]])
    M1 = np.block([[np.eye(m), np.zeros((m,m))], [np.zeros((m,m)), mats[3]]])
    wv,_ = eig(M0, M1); wv = wv[np.isfinite(wv)]
    return wv[np.argsort(np.abs(wv - 1j*xi0))[:2]]/1j
dOs = np.logspace(-4, np.log10(2e-2), 16)
splits = np.array([abs((r_:=kap_roots(Om0+d))[0].real - r_[1].real) for d in dOs])
with (OUTPUT_DATA_DIR / "Figure7b_puiseux_split_sqrt.csv").open("w", encoding="utf-8-sig") as f:
    f.write("# Figure 1(d) [was 7b] QEP root separation vs detuning, EXTENDED range 1e-4..2e-2 "
            f"(>2 decades). Reference 2C*sqrt(dOmega), C={C:.6f}.\n")
    f.write("Omega_minus_Omega0,root_separation,ref_2C_sqrt\n")
    for d_, s_ in zip(dOs, splits):
        f.write(f"{d_:.6e},{s_:.6e},{2*C*np.sqrt(d_):.6e}\n")

fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.2))
# (a) 标量根碰撞
dO = d1a.iloc[:,0].values
rp, rm, ip_, im_ = (d1a.iloc[:,k].values for k in (1,2,3,4))
a = ax[0,0]
a.plot(dO, rp, '-', color="C0", lw=1.6, label=r"$\mathrm{Re}\,\xi_+$")
a.plot(dO, rm, '-', color="C3", lw=1.6, label=r"$\mathrm{Re}\,\xi_-$")
a.plot(dO, ip_, '--', color="C0", lw=1.1, label=r"$\mathrm{Im}\,\xi_+$")
a.plot(dO, im_, '--', color="C3", lw=1.1, label=r"$\mathrm{Im}\,\xi_-$")
a.plot([0],[xi0],'k*',ms=13,zorder=6)
a.axvline(0,color="0.6",lw=0.6,ls=":")
a.set_xlabel(r"$\Omega-\Omega_0$",fontsize=11); a.set_ylabel(r"$\xi$",fontsize=11)
a.legend(fontsize=8,frameon=False,loc="upper left",ncol=2)
a.set_title("(a)",fontsize=11,loc="left"); a.tick_params(labelsize=9)
# (b) monodromy 回路(tidy: 按curve/order连线)
b = ax[0,1]
for cv,col in (("root_1","C0"),("root_2","C3")):
    g = d1b[d1b["curve"]==cv].sort_values("order")
    b.plot(g["Re_xi"],g["Im_xi"],'-',color=col,lw=1.6,
           label=r"$\xi_1(\theta)$" if cv=="root_1" else r"$\xi_2(\theta)$")
    b.plot(g["Re_xi"].iloc[0],g["Im_xi"].iloc[0],'o',color=col,mfc='w',ms=6,zorder=5)
    b.plot(g["Re_xi"].iloc[-1],g["Im_xi"].iloc[-1],'s',color=col,ms=6,zorder=5)
b.plot([xi0],[0],'k*',ms=13,zorder=6)
b.set_xlabel(r"$\mathrm{Re}\,\xi$",fontsize=11); b.set_ylabel(r"$\mathrm{Im}\,\xi$",fontsize=11)
b.legend(fontsize=8,frameon=False,loc="upper right")
b.set_title("(b)",fontsize=11,loc="left"); b.tick_params(labelsize=9)
# (c) QEP 两支
dOq = d7a.iloc[:,0].values
qp, qm = d7a.iloc[:,1].values, d7a.iloc[:,2].values
c = ax[1,0]
pos = dOq>1e-9; neg = dOq<-1e-9
c.plot(dOq[pos],qp[pos],'o',color="C0",mfc='w',ms=3.2,label=r"$\mathrm{Re}\,\xi_+$ (real)")
c.plot(dOq[pos],qm[pos],'s',color="C3",mfc='w',ms=3.2,label=r"$\mathrm{Re}\,\xi_-$")
c.plot(dOq[neg],qp[neg],'^',color="C2",mfc='w',ms=3.2,label="complex pair (Re)")
c.axvline(0,color="0.6",lw=0.6,ls=":")
c.set_xlabel(r"$\Omega-\Omega_0$",fontsize=11); c.set_ylabel(r"$\mathrm{Re}\,\xi_\pm$",fontsize=11)
c.legend(fontsize=8,frameon=False,loc="lower left")
c.set_title("(c)",fontsize=11,loc="left"); c.tick_params(labelsize=9)
# (d) log-log 分裂, 扩范围
d = ax[1,1]
d.loglog(dOs,splits,'o',color="C0",mfc='w',ms=4.5,label="root separation")
d.loglog(dOs,2*C*np.sqrt(dOs),'k-',lw=0.9,label=r"$2C\sqrt{\Omega-\Omega_0}$")
d.set_xlabel(r"$\Omega-\Omega_0$",fontsize=11); d.set_ylabel(r"$|\xi_+-\xi_-|$",fontsize=11)
d.legend(fontsize=8,frameon=False,loc="upper left")
d.set_title("(d)",fontsize=11,loc="left"); d.tick_params(labelsize=9)
fig.tight_layout()
fig.savefig(FIGURE_OUTPUT_DIR / "Figure1.pdf"); fig.savefig(FIGURE_OUTPUT_DIR / "Figure1_600dpi.png",dpi=600)
plt.close(fig); print("[OK] Figure1 (2x2 合并1+7, 面板d扩到2.3 decades)")

# ================= Figure 2 (1x3): 旧2+8a+8b =================
d2  = rd("Figure2_krein_signature_branch.csv")
d8a = rd("Figure8a_krein_phase_diagram.csv")
d8b = rd("Figure8b_real_branch_separation.csv")
fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.2))
# (a) 分支按 tau 着色 (x=xi, y=Omega)
xi2, Om2, tau = d2.iloc[:,0].values, d2.iloc[:,1].values, d2.iloc[:,2].values
a = ax[0]
a.plot(xi2[tau>0], Om2[tau>0], '.', color="C0", ms=5, label=r"$\tau=+1$ (forward)")
a.plot(xi2[tau<0], Om2[tau<0], '.', color="C3", ms=5, label=r"$\tau=-1$ (backward)")
a.plot([xi0],[Om0],'k*',ms=13,zorder=6)
a.set_xlabel(r"$\xi=kh$",fontsize=11); a.set_ylabel(r"$\Omega$",fontsize=11)
a.legend(fontsize=8,frameon=False,loc="upper center")
a.set_title("(a)",fontsize=11,loc="left"); a.tick_params(labelsize=9)
# (b) 相图
Om8 = pd.to_numeric(d8a.iloc[:,0],errors="coerce").values
xlo = pd.to_numeric(d8a.iloc[:,1],errors="coerce").values
xhi = pd.to_numeric(d8a.iloc[:,3],errors="coerce").values
b = ax[1]
mlo, mhi = ~np.isnan(xlo), ~np.isnan(xhi)
b.plot(xhi[mhi],Om8[mhi],'.',color="C0",ms=5,label=r"$\tau=+1$ (S$_1$)")
b.plot(xlo[mlo],Om8[mlo],'.',color="C3",ms=5,label=r"$\tau=-1$ (S$_{2b}$)")
b.plot([xi0],[Om0],'k*',ms=13,zorder=6)
b.set_xlabel(r"$\xi=kh$",fontsize=11); b.set_ylabel(r"$\Omega$",fontsize=11)
b.legend(fontsize=8,frameon=False,loc="upper center")
b.set_title("(b)",fontsize=11,loc="left"); b.tick_params(labelsize=9)
# (c) veering
Obv = pd.to_numeric(d8b.iloc[:,0],errors="coerce").values
sep = pd.to_numeric(d8b.iloc[:,1],errors="coerce").values
ref = pd.to_numeric(d8b.iloc[:,2],errors="coerce").values
c = ax[2]
c.plot(Obv,sep,'-',color="C4",lw=1.4,label="root separation")
mref = ~np.isnan(ref)
c.plot(Obv[mref],ref[mref],'k--',lw=0.9,label=r"$2C\sqrt{\Omega-\Omega_0}$")
c.axvline(Om0,color="0.6",lw=0.6,ls=":")
c.set_xlabel(r"$\Omega$",fontsize=11); c.set_ylabel(r"$\xi_+-\xi_-$",fontsize=11)
c.legend(fontsize=8,frameon=False,loc="upper left")
c.set_title("(c)",fontsize=11,loc="left"); c.tick_params(labelsize=9)
fig.tight_layout()
fig.savefig(FIGURE_OUTPUT_DIR / "Figure2.pdf"); fig.savefig(FIGURE_OUTPUT_DIR / "Figure2_600dpi.png",dpi=600)
plt.close(fig); print("[OK] Figure2 (1x3 合并2+8, tau=+-1)")

# ================= Figure 3: 图例 w+xu0 =================
d3a, d3b = rd("Figure3a_ZGV_mode_shape.csv"), rd("Figure3b_linearly_growing_mode.csv")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
z, ux, uz = d3a.iloc[:,0].values, d3a.iloc[:,1].values, d3a.iloc[:,2].values
a = ax[0]
a.plot(ux, z, '-', color="C0", lw=1.7, label=r"$\mathrm{Re}\,u_x$ (even)")
a.plot(uz, z, '-', color="C3", lw=1.7, label=r"$\mathrm{Im}\,u_z$ (odd)")
a.axvline(0,color="0.7",lw=0.6)
a.set_xlabel("displacement (normalized)",fontsize=11); a.set_ylabel(r"$z/h$",fontsize=11)
a.legend(fontsize=8.5,frameon=False,loc="upper left")
a.set_title("(a)",fontsize=11,loc="left"); a.tick_params(labelsize=9)
x3, amp, asym = d3b.iloc[:,0].values, d3b.iloc[:,1].values, d3b.iloc[:,2].values
b = ax[1]
b.plot(x3, amp, '-', color="C0", lw=1.7, label=r"$\|w+x\,u_0\|$")
b.plot(x3, asym, 'k--', lw=0.9, label=r"$x\,\|u_0\|$")
b.set_xlabel(r"$x/h$",fontsize=11); b.set_ylabel("generalized-mode amplitude",fontsize=11)
b.legend(fontsize=8.5,frameon=False,loc="upper left")
b.set_title("(b)",fontsize=11,loc="left"); b.tick_params(labelsize=9)
fig.tight_layout()
fig.savefig(FIGURE_OUTPUT_DIR / "Figure3.pdf"); fig.savefig(FIGURE_OUTPUT_DIR / "Figure3_600dpi.png",dpi=600)
plt.close(fig); print("[OK] Figure3 (图例 w+xu0)")

# ================= Figure 4: 硅, 无注释无标题 =================
d4 = rd("Figure4_silicon_two_axes.csv")
xi4, O100, O110 = d4.iloc[:,0].values, d4.iloc[:,1].values, d4.iloc[:,2].values
ep100, ep110 = (0.897370, 2.174094), (0.824252, 2.187395)
fig, a = plt.subplots(figsize=(5.2, 3.9))
a.plot(xi4, O100, '-', color="C3", lw=1.7, label=r"S$_1$, [100]")
a.plot(xi4, O110, '-', color="C0", lw=1.7, label=r"S$_1$, [110]")
a.plot(*ep100, '*', color="C3", ms=14, zorder=6)
a.plot(*ep110, '*', color="C0", ms=14, zorder=6)
a.axhline(2.266338, color="0.5", lw=0.8, ls=":", label=r"S$_1$ cutoff")
a.set_xlabel(r"$\xi=kh$",fontsize=12); a.set_ylabel(r"$\Omega=\omega h/c_T$",fontsize=12)
a.legend(fontsize=9,frameon=False,loc="upper left")
a.tick_params(labelsize=10)
fig.tight_layout()
fig.savefig(FIGURE_OUTPUT_DIR / "Figure4.pdf"); fig.savefig(FIGURE_OUTPUT_DIR / "Figure4_600dpi.png",dpi=600)
plt.close(fig); print("[OK] Figure4 (无注释无标题)")

# ================= Figure 5: run10 新数据 =================
d5 = rd("Figure5_spectral_convergence.csv")
N5 = d5.iloc[:,0].values
pos5, rj5, so5 = d5.iloc[:,1].values, d5.iloc[:,2].values, d5.iloc[:,3].values
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
a = ax[0]
a.semilogy(N5, pos5, 'o-', color="C0", mfc='w', ms=5,
           label=r"$|\Delta\Omega_0|+|\Delta\xi_0|$")
fit = np.polyfit(N5[:2], np.log10(pos5[:2]), 1)
a.set_xlabel(r"collocation order $N$",fontsize=11)
a.set_ylabel("position error vs $N{=}80$",fontsize=11)
a.set_ylim(1e-14, 1e-5)
a.legend(fontsize=8.5,frameon=False,loc="upper right")
a.set_title("(a)",fontsize=11,loc="left"); a.tick_params(labelsize=9)
b = ax[1]
b.semilogy(N5, rj5, 's-', color="C3", mfc='w', ms=5, label=r"Jordan residual $r_J$")
b.semilogy(N5, so5, '^-', color="C2", mfc='w', ms=5, label=r"self-orthogonality $s_\perp$")
b.set_xlabel(r"collocation order $N$",fontsize=11)
b.set_ylabel("verification residual",fontsize=11)
b.set_ylim(1e-13, 1e-4)
b.legend(fontsize=8.5,frameon=False,loc="upper right")
b.set_title("(b)",fontsize=11,loc="left"); b.tick_params(labelsize=9)
fig.tight_layout()
fig.savefig(FIGURE_OUTPUT_DIR / "Figure5.pdf"); fig.savefig(FIGURE_OUTPUT_DIR / "Figure5_600dpi.png",dpi=600)
plt.close(fig); print("[OK] Figure5 (run10单源数据, verification residual)")
print("全部完成")
