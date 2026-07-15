# -*- coding: utf-8 -*-
"""run07: 硅 (001) 晶片, 沿 [100] 与 [110] 主轴的 S1-ZGV(矢状面, SH 解耦)。
对每个方向: 带边牛顿定位 + Jordan/自正交证书 + Puiseux 分裂标度。
文献锚点: Prada, Clorennec, Murray, Royer, JASA 126(2):620 (2009) — 共振在 S1 频率极小处,
[100]/[110] 方向依赖; Kiefer, Mezil, Prada, Sci. Adv. (2023) — 点源响应由两主轴 ZGV 频率主导。"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from aniso_core import assemble_sagittal, zgv_newton, sym_branch_Omegas, puiseux_slope_qep
from project_paths import OUTPUT_DIR, ensure_output_dirs

ensure_output_dirs()

# 硅: C11=165.7, C12=63.9, C44=79.6 GPa, rho=2329 kg/m3
C11, C12, C44, rho = 165.7e9, 63.9e9, 79.6e9, 2329.0
cT = np.sqrt(C44/rho)                       # 5846 m/s 参考横波速
def fd(Om): return Om*cT/np.pi/1e3          # MHz*mm (d=2h)

cases = {
    "[100]": dict(c11=C11/C44, c13=C12/C44, c33=C11/C44, c55=1.0),
    "[110]": dict(c11=(C11+C12+2*C44)/(2*C44), c13=C12/C44, c33=C11/C44, c55=1.0),
}
S1_cutoff = np.sqrt(C11/C44)*np.pi/2        # 对称族纵型截止 (两方向相同, c33 同)
print(f"[硅] cT_ref={cT:.1f} m/s, S1截止 Omega={S1_cutoff:.4f} (f·d={fd(S1_cutoff):.4f} MHz·mm)")

out = {"S1_cutoff_Omega": float(S1_cutoff), "S1_cutoff_fd": float(fd(S1_cutoff))}
fig, ax = plt.subplots(figsize=(7.2, 5))
colors = {"[100]": "C3", "[110]": "C0"}

for name, cc in cases.items():
    mats = assemble_sagittal(**cc, N=48)
    n = mats[4]
    # 分支追踪: 从小 xi 处的 S1 (截止附近唯一对称支) 出发, 按连续性跟随
    xis = np.linspace(0.10, 1.30, 41)
    branch, vecs = [], []
    Om_prev = None
    for x in xis:
        br = sym_branch_Omegas(mats, x, window=(1.7, S1_cutoff + 0.55))
        if not br:
            branch.append(np.nan); vecs.append(None); continue
        if Om_prev is None:
            pick = br[0]                                # 起点: 窗口内最低 = S1
        else:
            pick = min(br, key=lambda t: abs(t[0] - Om_prev))   # 连续性选择
        Om_prev = pick[0]
        branch.append(pick[0]); vecs.append(pick[1])
    branch = np.array(branch)
    m = int(np.nanargmin(branch))
    r = zgv_newton(mats, branch[m], xis[m], u=vecs[m][:2*n]/np.linalg.norm(vecs[m][:2*n]))
    assert abs(r["Omega0"]) > 1.0, f"牛顿塌缩到平凡解: {r['Omega0']}" 
    Om0, xi0 = r["Omega0"].real, r["xi0"].real
    slope, _ = puiseux_slope_qep(mats, Om0, xi0)
    key = name.strip("[]")
    out[f"Si_{key}"] = dict(
        Omega0=Om0, xi0=xi0, fd_MHzmm=float(fd(Om0)),
        below_cutoff=bool(Om0 < S1_cutoff),
        res_mode=float(r["res_mode"]), res_jordan=float(r["res_jordan"]),
        q_selforth=float(r["q_selforth"]), smin_ratio=float(r["smin_ratio"]),
        reality=float(abs(r["Omega0"].imag) + abs(r["xi0"].imag)),
        puiseux_slope=float(slope))
    print(f"[Si {name}] Omega0={Om0:.8f}, xi0={xi0:.8f}  →  f·d = {fd(Om0):.4f} MHz·mm "
          f"(截止下方: {Om0 < S1_cutoff})")
    print(f"          证书: 模态残差={r['res_mode']:.1e}, Jordan残差={r['res_jordan']:.1e}, "
          f"自正交量={r['q_selforth']:.1e}, Puiseux斜率={slope:.4f}")
    ax.plot(xis, branch, 'o-', ms=3, color=colors[name], label=f"S$_1$ 分支 {name}")
    ax.plot([xi0], [Om0], '*', ms=16, color=colors[name])
    ax.annotate(f"ZGV {name}\nf·d={fd(Om0):.3f} MHz·mm", (xi0, Om0),
                textcoords="offset points", xytext=(10, -22), fontsize=8)

# 各向异性分裂(两主轴 ZGV 频差) —— Sci Adv 拍频共振的频率骨架
df = abs(out["Si_110"]["fd_MHzmm"] - out["Si_100"]["fd_MHzmm"])
out["Si_anisotropy_split_fd"] = float(df)
out["PASS_silicon"] = bool(all(out[f"Si_{k}"]["res_jordan"] < 1e-8 and
                               out[f"Si_{k}"]["q_selforth"] < 1e-6 and
                               out[f"Si_{k}"]["below_cutoff"] and
                               abs(out[f"Si_{k}"]["puiseux_slope"] - 0.5) < 0.05
                               for k in ("100", "110")))
print(f"[各向异性] 两主轴 ZGV 频差 Δ(f·d) = {df:.4f} MHz·mm "
      f"(点源响应双峰间距的预测值, 对接 Sci Adv 拍频图像)")

ax.axhline(S1_cutoff, color='k', lw=.8, ls=':', label=f"S$_1$ 截止 (f·d={fd(S1_cutoff):.3f})")
ax.set_xlabel(r"$\xi = k h$"); ax.set_ylabel(r"$\Omega = \omega h / c_T$")
ax.set_title("硅(001)片: 两主轴的S$_1$-ZGV — 各向异性使EP频率方向依赖")
ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUTPUT_DIR / "fig7_silicon.png", dpi=160)
results_file = OUTPUT_DIR / "results_07.json"
with results_file.open("w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2, ensure_ascii=False)
print(f"[OK] {OUTPUT_DIR / 'fig7_silicon.png'} / {results_file} 已生成")
