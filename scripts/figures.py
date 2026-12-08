"""Figures of the Letter (figures/fig1-3) and of the Supplemental Material
(figures/figS1-S2). Fig. 1 also reads paper/numbers.tex, so run
scripts/make_numbers.py first."""

import json
import os
import sys

import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import figstyle as FS  # noqa: E402
from figstyle import C, plt  # noqa: E402
from nmp import materials as M, polarization as PZ  # noqa: E402

R = os.path.join(FS.ROOT, "results")
QE = 1.602176634e-19


def load(n):
    return json.load(open(os.path.join(R, n)))


# --------------------------------------------------------------------- Fig. 1
def numbers():
    """The macros of paper/numbers.tex (written by make_numbers.py), so that the
    overview figure quotes exactly the numbers of the text."""
    import re
    txt = open(os.path.join(FS.ROOT, "paper", "numbers.tex")).read()
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", txt))


def _block(ax, x0, y0, w, h, dx, dy, fc, ec="0.25", lw=0.5, z=1, top=True):
    """An oblique-projection box: front face, right side face and top face."""
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(fc)
    side = (0.80 * r, 0.80 * g, 0.80 * b)
    lid = (min(1, 0.55 + 0.45 * r), min(1, 0.55 + 0.45 * g), min(1, 0.55 + 0.45 * b))
    ax.add_patch(plt.Polygon([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)],
                             fc=fc, ec=ec, lw=lw, zorder=z))
    ax.add_patch(plt.Polygon([(x0 + w, y0), (x0 + w + dx, y0 + dy), (x0 + w + dx, y0 + h + dy), (x0 + w, y0 + h)],
                             fc=side, ec=ec, lw=lw, zorder=z))
    if top:
        ax.add_patch(plt.Polygon([(x0, y0 + h), (x0 + w, y0 + h), (x0 + w + dx, y0 + h + dy), (x0 + dx, y0 + h + dy)],
                                 fc=lid, ec=ec, lw=lw, zorder=z))


def _clip(p, d, W, D):
    """Segment of the line p + t d inside the rectangle [0, W] x [0, D] (Liang-Barsky)."""
    t0, t1 = -1e9, 1e9
    for pi, di, lo, hi in ((p[0], d[0], 0.0, W), (p[1], d[1], 0.0, D)):
        if abs(di) < 1e-12:
            if pi < lo or pi > hi:
                return None
            continue
        a, b = (lo - pi) / di, (hi - pi) / di
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    if t0 >= t1:
        return None
    return (p[0] + t0 * d[0], p[1] + t0 * d[1]), (p[0] + t1 * d[0], p[1] + t1 * d[1])


def _box(ax, x, y, w, h, col, title, body, note=None, reg=None):
    """A rounded box with a coloured title, body text and a grey note."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6",
                                fc="white", ec=col, lw=1.0, zorder=2))
    cx = x + w / 2
    ts = [ax.text(cx, y + h - 0.45, title, ha="center", va="top", fontsize=7.3, color=col, zorder=3),
          ax.text(cx, y + h - 1.85, body, ha="center", va="top", fontsize=6.8, linespacing=1.3, zorder=3)]
    if note:
        ts.append(ax.text(cx, y + 0.45, note, ha="center", va="bottom", fontsize=6.5,
                          color="0.35", linespacing=1.25, zorder=3))
    if reg is not None:
        reg.append(((x, y, w, h), ax, ts))


def _check_layout(fig, boxes, groups):
    """Fail if any text leaves its box or if two texts overlap."""
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    bad = []
    for (x, y, w, h), ax, ts in boxes:
        (bx0, by0), (bx1, by1) = ax.transData.transform([(x, y), (x + w, y + h)])
        ext = [t.get_window_extent(rnd) for t in ts]
        for t, e in zip(ts, ext):
            if e.x0 < bx0 + 2 or e.x1 > bx1 - 2 or e.y0 < by0 + 1 or e.y1 > by1 - 1:
                bad.append("outside box: " + t.get_text()[:40])
        for a in range(len(ext)):
            for b in range(a + 1, len(ext)):
                if ext[a].overlaps(ext[b]):
                    bad.append("overlap in box: " + ts[a].get_text()[:30] + " / " + ts[b].get_text()[:30])
    for ts in groups:
        ext = [(t, t.get_window_extent(rnd)) for t in ts if t.get_text().strip()]
        for a in range(len(ext)):
            for b in range(a + 1, len(ext)):
                if ext[a][1].overlaps(ext[b][1]):
                    bad.append("overlap: " + ext[a][0].get_text()[:30] + " / " + ext[b][0].get_text()[:30])
    W = fig.bbox.width
    for ax in fig.axes:
        for t in ax.texts:
            e = t.get_window_extent(rnd)
            if e.x0 < 0 or e.x1 > W:
                bad.append("off the figure: " + t.get_text()[:40])
    if bad:
        raise SystemExit("Fig. 1 layout problems:\n  " + "\n  ".join(bad))


def fig1():
    """Overview figure, one column.
    (a) Sketch of one misfit dislocation in a stretched film: the film has one more plane of atoms
    than the substrate below it, and the end of that extra plane lies in the interface, next to the
    electron sheet. Not to scale.
    (b) The charge per length of the line, |Lambda|: the three textbook choices and what the data
    allow, all with the numbers of paper/numbers.tex."""
    N = numbers()
    sh = load("shen_analysis.json")["baseline"]["77K_mu2_0"]
    lam = {k: v["Lambda_e_per_nm"] for k, v in sh["predictions_t100"].items()}
    assert "%.2f" % abs(lam["bulk-terminated (H, improper)"]) == N["LamBulkAlGaN"]
    assert "%.2f" % abs(lam["electron counting"]) == N["LamECRAlGaN"]
    f = lambda k: float(N[k])  # noqa: E731

    fig = plt.figure(figsize=(3.4, 3.28))
    # ------------------------------------------------------------ (a) sketch
    ax = fig.add_axes([0.0, 1.0 - 1.55 / 3.28, 1.0, 1.55 / 3.28])
    ax.set_xlim(0, 34)
    ax.set_ylim(-1.2, 16.5)
    ax.axis("off")
    ax.text(0.0, 16.4, "(a)", fontsize=9, fontweight="bold", va="top")
    gan_c, film_c = "#F3DFB3", "#D3E0EC"
    x0, x1, yi = 1.5, 22.5, 6.0                     # sketch box and interface height
    ax.add_patch(Rectangle((x0, 0.6), x1 - x0, yi - 0.6, fc=gan_c, ec="none", zorder=0))
    ax.add_patch(Rectangle((x0, yi), x1 - x0, 7.6, fc=film_c, ec="none", zorder=0))
    ns = 10                                         # planes in the substrate
    xs = np.linspace(x0 + 1.0, x1 - 1.0, ns)
    xf = np.linspace(x0 + 1.0, x1 - 1.0, ns + 1)    # one more plane in the film
    for xa in xs:
        ax.plot([xa, xa], [0.6, yi], color="0.35", lw=0.7, zorder=2)
    for k, xa in enumerate(xf):
        xb = xs[min(k, ns - 1)] if k != 5 else xf[5]
        extra = (k == 5)
        col, lw = (C["bulk"], 1.6) if extra else ("0.35", 0.7)
        # planes bend slightly to meet the substrate planes (all but the extra one)
        if not extra:
            j = k if k < 5 else k - 1
            ax.plot([xs[j], xf[k]], [yi, yi + 1.6], color=col, lw=lw, zorder=2)
            ax.plot([xf[k], xf[k]], [yi + 1.6, yi + 7.6], color=col, lw=lw, zorder=2)
        else:
            ax.plot([xb, xb], [yi + 0.35, yi + 7.6], color=col, lw=lw, zorder=3)
    ax.plot(xf[5], yi + 0.35, "o", ms=4.2, mfc="white", mec=C["bulk"], mew=1.1, zorder=4)
    ax.axhline(yi, xmin=x0 / 34, xmax=x1 / 34, color="0.2", lw=0.6, ls=(0, (3, 2)), zorder=1)
    # electron sheet just below the interface
    xe = np.linspace(x0 + 0.5, x1 - 0.5, 34)
    ax.plot(xe, np.full_like(xe, yi - 0.75), "o", ms=1.6, color="#2B6CB0", zorder=3)
    fs = 6.8
    ax.text(x0, yi + 7.9, "film, Al$_{0.22}$Ga$_{0.78}$N (stretched)", fontsize=fs, va="bottom")
    ax.text(x0, 0.3, "GaN", fontsize=fs, va="top")
    ax.text(x1 + 0.6, yi + 4.6, "one extra plane\nof atoms in the film", fontsize=fs, va="center",
            color=C["bulk"])
    ax.annotate("", xy=(xf[5] + 0.3, yi + 4.6), xytext=(x1 + 0.5, yi + 4.6),
                arrowprops=dict(arrowstyle="-", lw=0.5, color=C["bulk"]))
    ax.text(x1 + 0.6, yi + 0.9, "its end, in the\ninterface, carries\na charge $\\Lambda$ per length", fontsize=fs,
            va="center")
    ax.annotate("", xy=(xf[5] + 0.45, yi + 0.4), xytext=(x1 + 0.5, yi + 0.9),
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
    ax.text(x1 + 0.6, yi - 2.4, "electron sheet", fontsize=fs, va="center", color="#2B6CB0")
    ax.annotate("", xy=(x1 - 0.6, yi - 0.75), xytext=(x1 + 0.5, yi - 2.4),
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#2B6CB0"))

    # ------------------------------------------------------------ (b) number line
    ax = fig.add_axes([0.37, 0.26 / 3.28, 0.60, 1.30 / 3.28])
    rows = ["Shen, from the\nelectron density", "Shen, from the\nmobility drop",
            "Shen, largest\nallowed by mobility"]
    y = [2.55, 1.3, 0.0]
    # everything as a fraction of the bare-end charge, so that every kind of dislocation fits one axis
    fe = f("LamECRAlGaN") / f("LamBulkAlGaN")
    for xv, col, ls in ((1.0, C["bulk"], "-"), (fe, C["ecr"], "--"), (0.0, C["neutral"], ":")):
        ax.axvline(xv, color=col, lw=0.9, ls=ls, zorder=1)
    ax.text(1.0 - 0.02, 3.38, "bare end\n(H recipe)", color=C["bulk"], fontsize=6.5, ha="right", va="top")
    ax.text(0.065, 3.38, "neutral (ZB recipe) and\nelectron counting", color="0.2", fontsize=6.5,
            ha="left", va="top")
    lp, sg = f("FracLP"), f("FracLPsig")
    ax.errorbar([lp], [y[0] + 0.17], xerr=[[sg], [sg]], fmt="o", ms=3.5, color="black", capsize=2, lw=0.9,
                zorder=4)
    # the same estimate if the GaN under the barriers is compressed as MOCVD GaN on sapphire often is
    # (scripts/run_gan_strain.py; Kisielowski et al. 1996)
    if "GanFracTyp" in N:
        gp, gs = f("GanFracTyp"), f("GanSigTyp")
        ax.errorbar([gp], [y[0] - 0.22], xerr=[[gs], [gs]], fmt="o", ms=3.5, mfc="white", color="black",
                    capsize=2, lw=0.9, zorder=4)
        ax.text(gp, y[0] - 0.5, "GaN under the barrier compressed", fontsize=5.5,
                va="center", ha="center", color="0.25")
    # mobility, with each line treated exactly and with the strain field around it in hexagonal
    # elasticity (scripts/run_line_aniso.py): the range over the kinds of dislocation and the constants,
    # and the most the lines may carry
    lo, hi = f("AniFracLo"), f("AniFracHi")
    ax.barh(y[1], hi - lo, left=lo, height=0.34, color=C["fit"], zorder=2)
    ax.barh(y[2], f("AniStrictFracHi"), height=0.34, color=C["fit"], alpha=0.45, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=6.5)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", top=False)   # no ticks running through the labels at the top
    ax.set_ylim(-0.4, 3.45)
    ax.set_xlim(0, 1.3)
    ax.set_xlabel("dislocation charge, as a fraction of the bare-end charge", fontsize=7)
    ax.text(-0.234, 3.72, "(b)", transform=ax.transData, fontsize=9, fontweight="bold", va="top",
            ha="left", clip_on=False)
    FS.save(fig, "fig1")


def figS1():
    """Former Fig. 1(b): interface charge of AlN on relaxed GaN versus relaxation."""
    d = M.dft()
    fig, ax2 = plt.subplots(figsize=(2.6, 1.5))
    aln = M.algan(1.0, 300.0, d)
    gan = M.algan(0.0, 300.0, d)
    eps_c = (gan["a"] - aln["a"]) / aln["a"]
    lim = PZ.line_charge_limits(aln, eps_c)
    r = np.linspace(0, 1, 101)
    for name, col, lab in (("neutral", C["neutral"], r"neutral lines ($\Lambda=0$; ZB recipe)"),
                           ("electron counting", C["ecr"], "electron-counting lines"),
                           ("bulk-terminated", C["bulk"], "bare ends (H recipe)")):
        s = [PZ.to_cm2(PZ.sigma_decomposed(aln, gan, x, lim[name])) / 1e13 for x in r]
        ax2.plot(r, s, color=col, label=lab, ls="--" if name == "electron counting" else "-")
    # dislocations charged as in the Shen samples: the same fraction of the way from bare ends
    # to electron counting as the fitted AlGaN line charge (as for WangFit in make_numbers.py)
    sh = json.load(open(os.path.join(FS.ROOT, "results", "shen_analysis.json")))["baseline"]["77K_mu2_0"]
    pr = sh["predictions_t100"]
    lbt = pr["bulk-terminated (H, improper)"]["Lambda_e_per_nm"]
    lec = pr["electron counting"]["Lambda_e_per_nm"]
    frac = (sh["Lambda_fit_e_per_nm"] - lbt) / (lec - lbt)
    lam_w = lim["bulk-terminated"] + frac * (lim["electron counting"] - lim["bulk-terminated"])
    s = [PZ.to_cm2(PZ.sigma_decomposed(aln, gan, x, lam_w)) / 1e13 for x in r]
    ax2.plot(r, s, color="0.15", lw=1.2, label="charged as in the Shen samples", zorder=3)
    ax2.set_xlabel(r"relaxed fraction $r$ of the AlN film")
    ax2.set_ylabel(r"interface charge ($10^{13}\,e\,\mathrm{cm}^{-2}$)")
    ax2.set_xlim(0, 1)
    # labels written next to the lines (no legend box crossing the lines)
    ax2.text(0.42, 7.05, "neutral (ZB recipe) and\nelectron counting (dashed)", color=C["neutral"], fontsize=6,
             ha="left", va="bottom")
    ax2.text(0.92, 3.0, "Shen charge", color="0.15", fontsize=6, ha="right", va="top")
    ax2.text(0.04, 3.2, "bare ends\n(H recipe)", color=C["bulk"], fontsize=6, ha="left", va="top")
    ax2.set_ylim(0, 9.2)
    FS.save(fig, "figS1")


# --------------------------------------------------------------------- Fig. 2
def fig2():
    pol = load("dft_polarization.json")
    slab = load("dft_slab.json")
    fig, axs = plt.subplots(1, 2, figsize=(5.25, 2.05), gridspec_kw={"wspace": 0.45})
    ax = axs[0]
    FS.label(ax, "(a)", x=-0.27)
    for name, col in (("AlN", C["ecr"]), ("GaN", C["bulk"])):
        p = pol[name]["path"]
        u = [x["u"] for x in p]
        P = np.array([x["P_unwrapped"] for x in p]) - p[-1]["P_unwrapped"]
        ax.plot(u, P, "o-", color=col, ms=2.5, label=name)
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlabel(r"N position in the cell, $u$")
    ax.set_ylabel(r"polarization change (C m$^{-2}$)")
    ax.legend(frameon=False, loc="upper right")
    ax = axs[1]
    FS.label(ax, "(b)", x=-0.27)
    txt = []
    for name, col in (("AlN", C["ecr"]), ("GaN", C["bulk"])):
        s = slab[name]["slabs"][-1]
        dd = np.loadtxt(os.path.join(FS.ROOT, "dft", "runs", "slab_%s_%d" % (name, s["nbilayers"]),
                                     "potential_profile.txt"))
        z, vm = dd[:, 0], dd[:, 2]
        z0, z1 = s["nitride_extent_A"]
        zm = (z0 + z1) / 2
        sel = (z > z0 + 1.0) & (z < z1 - 1.0)
        v0 = np.interp(zm, z, vm)
        ax.plot(z[sel] - zm, vm[sel] - v0, color=col, label=name)
        m0, m1 = s["central_region_A"]
        zz = np.linspace(m0, m1, 2)
        ax.plot(zz - zm, s["slope_eV_per_A"] * (zz - zm), color="black", lw=0.6, ls="--")
        txt.append(r"%s face charge $%.3f$, ZB $%.3f$" % (
            name, slab[name]["sigma_from_field_Cm2"][-1],
            pol[name]["P_H"] - 0.75 * pol[name]["quantum_Cm2"]))
    ax.text(0.04, 0.96, "\n".join(txt) + "\n" + r"(C m$^{-2}$)", transform=ax.transAxes, va="top", fontsize=6.5)
    ax.set_xlabel(r"position across the slab ($\mathrm{\AA}$)")
    ax.set_ylabel("potential energy (eV)")
    ax.legend(frameon=False, loc="lower right")
    FS.save(fig, "fig2")


# --------------------------------------------------------------------- Fig. 3
def fig3():
    """(a) Shen series; (b) Hiroki series; (c) relaxation that the AlN/GaN densities of Mondal et al.
    imply for each dislocation charge; (d) prediction for a compressed layer."""
    sh = load("shen_analysis.json")
    hk = load("hiroki_analysis.json")
    fs = 7.0
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.3), gridspec_kw={"wspace": 0.30, "hspace": 0.55})
    axs = axs.ravel()
    b = sh["baseline"]["77K_mu2_0"]
    # (a) Shen et al.
    ax = axs[0]
    FS.label(ax, "(a)", x=-0.15)
    t = [s_["t_nm"] for s_ in b["samples"]]
    ax.plot(t, [s_["nH_measured"] / 1e13 for s_ in b["samples"]], "o", mfc="white", mec="black", ms=4,
            label="measured, 77 K")
    ax.plot(t[:4], [s_["n2DEG_model"] / 1e13 for s_ in b["samples"][:4]], "-", color="0.4",
            label="model, strained")
    # neutral and electron-counting lines give nearly the same density, so their symbols sit
    # side by side instead of on top of each other
    for name, col, mk, xm in (("bulk-terminated (H, improper)", C["bulk"], "v", 100),
                              ("electron counting", C["ecr"], "^", 102.5),
                              ("neutral lines", C["neutral"], "s", 97.5)):
        ax.plot(xm, b["predictions_t100"][name]["n2DEG_model"] / 1e13, mk, color=col, ms=4.5)
    ax.text(107, b["predictions_t100"]["bulk-terminated (H, improper)"]["n2DEG_model"] / 1e13, "bare ends",
            fontsize=fs, color=C["bulk"], va="center")
    ax.text(107, b["predictions_t100"]["neutral lines"]["n2DEG_model"] / 1e13 + 0.04, "neutral or\nelectron\ncounting",
            fontsize=fs, color="0.25", va="center")
    ax.axvspan(65, 75, color="0.92", lw=0)
    ax.text(70, 0.42, "critical thickness", rotation=90, fontsize=6.5, color="0.4", ha="center",
            va="center")
    ax.set_xlabel("doped AlGaN thickness (nm)")
    ax.set_ylabel(r"electron density ($10^{13}$ cm$^{-2}$)")
    ax.set_ylim(0, 1.5)
    ax.set_xlim(15, 132)
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.legend(frameon=False, loc="lower left", fontsize=fs)
    # (b) Hiroki et al.: relaxation each line charge needs
    ax = axs[1]
    FS.label(ax, "(b)", x=-0.15)
    sets = (("0.25", "90", "25% Al, 90 nm"), ("0.35", "85", "35% Al, 85 nm"), ("0.45", "30", "45% Al, 30 nm"))
    best = [k for k in hk["as_measured"]["0.35"]["phi"]["0.5"]["relaxed"]["85"]["R_needed"]
            if k.startswith("Shen fraction best")][0]
    kinds = (("bulk-terminated", C["bulk"], "bare ends", -0.22),
             (best, C["fit"], "Shen charge", 0.0),
             ("neutral", C["neutral"], "neutral", 0.22))
    ax.fill_between([0.6, 1.4], 0, 0.20, color="0.88", lw=0)
    ax.text(1.43, 0.10, "X-ray map", fontsize=fs, ha="left", va="center", color="0.3")
    for i, (xs, t_, lab) in enumerate(sets):
        for name, col, kl, dx in kinds:
            v = [hk[tr][xs]["phi"][p]["relaxed"][t_]["R_needed"][name] for tr in ("as_measured", "scaled_to_77K")
                 for p in hk[tr][xs]["phi"]]
            ok = [x for x in v if x is not None]
            xx = i + dx
            if ok:
                ax.plot([xx, xx], [min(ok), max(ok)], color=col, lw=3.5, solid_capstyle="butt")
            if len(ok) < len(v):
                ax.annotate("", (xx, 1.08), (xx, 0.95 if not ok else max(ok)),
                            arrowprops=dict(arrowstyle="->", lw=0.9, color=col))
    ax.set_xticks(range(3))
    ax.set_xticklabels([x[2] for x in sets], fontsize=fs)
    ax.tick_params(axis="x", length=0)
    ax.axhline(1.0, color="0.6", lw=0.6, ls=":")
    ax.text(1.0, 1.015, "full relaxation", fontsize=fs, color="0.4", va="bottom", ha="center")
    for name, col, kl, dx in kinds:
        ax.plot([], [], color=col, lw=3.5, label=kl)
    ax.legend(frameon=False, fontsize=fs, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
              columnspacing=1.0, handlelength=1.2)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 1.35)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("relaxation needed, $r$")
    # (c) Mondal et al.: relaxation inferred from the AlN/GaN densities, for each dislocation charge
    ax = axs[2]
    FS.label(ax, "(c)", x=-0.15)
    mr = load("mondal_relaxation.json")
    tt = np.array(mr["t_nm"])
    hse = mr["cases"]["HSE"]["as_reported"]
    for k, col, mk, lab in (("bare ends", C["bulk"], "v", "bare ends (as reported)"),
                            ("Shen fraction", C["fit"], "o", "Shen charge"),
                            ("neutral", C["neutral"], "s", "neutral")):
        ax.plot(tt, hse[k], mk + "-", color=col, ms=4, lw=0.8, label=lab)
    ax.axhline(1.0, color="0.6", lw=0.6, ls=":")
    # the line stops below the key so that no label crosses it
    ax.plot([6.5, 6.5], [0, 0.62], color="0.6", lw=0.6, ls="--")
    ax.text(6.8, 0.03, "critical thickness", fontsize=fs, color="0.4", va="bottom")
    ax.set_xlim(0, 19)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("AlN thickness on GaN (nm)")
    ax.set_ylabel("relaxation needed, $r$")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.95), fontsize=fs)
    # (d) prediction: change of the interface charge as the compressed AlGaN relaxes
    ax = axs[3]
    FS.label(ax, "(d)", x=-0.15)
    pr = load("prediction.json")["cases"]["Al0.30Ga0.70N on GaN strained to AlN"]
    rr = np.linspace(0, 0.5, 2)
    kinds = (("bare ends", C["bulk"], "bare ends"),
             ("Shen fraction", C["fit"], "Shen, fixed"),
             ("neutral", C["neutral"], "neutral"),
             ("trapped (Shen)", C["ecr"], "Shen, trapped"))
    for k, col, lab in kinds:
        sl = sorted(pr[c][k]["slope_cm2_per_unit_R"] / 1e13 for c in ("PBEsol", "HSE"))
        ax.fill_between(rr, sl[0] * rr, sl[1] * rr, color=col, alpha=0.35, lw=0)
        ax.plot(rr, sl[0] * rr, color=col, lw=0.7)
        ax.plot(rr, sl[1] * rr, color=col, lw=0.7)
        ax.text(0.51, 0.5 * (sl[0] + sl[1]) / 2, lab, color=col, fontsize=fs, va="center", ha="left")
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 2.6)
    ax.set_xlabel(r"relaxed fraction $r$ of compressed Al$_{0.3}$Ga$_{0.7}$N")
    ax.set_ylabel(r"charge change ($10^{13}\,e\,\mathrm{cm}^{-2}$)")
    FS.save(fig, "fig3")


# --------------------------------------------------------------------- Fig. S1
def figS2():
    """Relaxation needed by the GaN/AlN hole gas versus the dislocation charge."""
    link = load("prb_link.json")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    fit = link["input"]
    key = "misfit + threading lines, mu_q_H = 95.0"
    r1 = fit["relaxed_fraction_f1"][key]
    a = fit["a_lattice_m"] * 1e9
    lam = np.linspace(0.05, 3.3, 300)
    ax.semilogy(lam, 100 * r1 / (lam * a) ** 2, color="black")
    ax.axhline(100, color="0.6", lw=0.6, ls=":")
    ax.text(1.4, 125, "full relaxation", fontsize=6, color="0.4")
    for name, col, lab in (("bulk-terminated (H, improper)", C["bulk"], "bare ends"),
                           ("Shen et al., largest strict mobility bound", C["fit"],
                            "largest charge allowed\nby the AlGaN mobility")):
        c = link["cases"][name]
        x, y = abs(c["Lambda_e_per_nm"]), 100 * c["fits"][key]["relaxed_fraction"]
        ax.plot(x, y, "o", color=col, ms=3.5)
        ax.annotate(lab, (x, y), xytext=(x + 0.25, y * 1.8), fontsize=6, color=col,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=col))
    ax.set_xlabel(r"$|\Lambda|$ (e nm$^{-1}$)")
    ax.set_ylabel("relaxation needed (% of mismatch)")
    ax.set_xlim(0, 3.4)
    FS.save(fig, "figS2")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "S1", "S2"]
    for w in which:
        {"1": fig1, "2": fig2, "3": fig3, "S1": figS1, "S2": figS2}[w]()
