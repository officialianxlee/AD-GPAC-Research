"""Figures of the revised paper and the filter characterisation values.

Two figures, written to ``figures/`` (or ``--out-dir``):

``workflow``  ``workflow.png`` (600 dpi) + ``workflow.pdf``. Panel A: feature extraction, one box per processing
              stage with its parameters. Panel B: nested leave-one-subject-out evaluation on the 63 development
              subjects, marking the steps fitted inside each training set. Every parameter shown is taken from the
              code (``gpac.preprocessing``, ``gpac.features``, ``gpac.models`` 77-configuration search).
``filter``    ``filter_response.png`` (600 dpi) + ``filter_response.pdf``: magnitude, passband detail and phase of
              the preprocessing filters (MNE FIR band-pass 0.5-45 Hz and FIR 50 Hz notch, both zero-phase, MNE
              default transition bandwidths, fs = 500 Hz), from ``gpac.preprocessing``. Deterministic: no subject
              data except the filter settings stored in one preprocessed ``.fif`` header.

``results/make_figures.json`` holds the filter characterisation (``filter_response``: gain and residual phase at
selected frequencies, kernel length, ``.fif`` header; ``filter_figure_values``: the values printed on the filter
figure).

Usage::

    python scripts/make_figures.py                     # both figures
    python scripts/make_figures.py --only filter
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gpac  # noqa: E402,F401  (first: single-threaded BLAS/OpenMP)
from gpac import config, preprocessing  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIGURES = ("workflow", "filter")
FIF_HEADER_SUBJECT = "sub-001"   # any preprocessed recording; its header holds the filter settings


def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = dict(python=sys.version.split()[0])
    for pkg in ("numpy", "scikit-learn", "pywavelets", "mne", "scipy", "matplotlib"):
        try:
            out[{"scikit-learn": "sklearn", "pywavelets": "pywt"}.get(pkg, pkg)] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def _rel(path: Path) -> str:
    """Repository-relative path for the JSON record (never an absolute path)."""
    try:
        return Path(path).resolve().relative_to(config.REPO_ROOT).as_posix()
    except ValueError:
        return Path(path).name


# ============================================================================================== workflow figure
C_DATA = ("#EDEDED", "#555555")   # data
C_PROC = ("#DCE9F5", "#1F4E79")   # fixed processing (no labels used)
C_FIT = ("#FCE4CC", "#B35900")    # fitted inside each training set (uses labels)
C_OUT = ("#E2F0D9", "#38761D")    # output / evaluation


def make_workflow(out_dir: Path) -> list[Path]:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7}):
        W, H = 7.16, 6.6  # IEEE two-column figure* width, inches
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis("off")

        def box(x, y, w, h, title, body, colors, ls="-", title_size=7.2, body_size=6.3):
            face, edge = colors
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                        fc=face, ec=edge, lw=1.0, ls=ls))
            ax.text(x + w / 2, y + h - 0.09, title, ha="center", va="top", fontsize=title_size,
                    fontweight="bold", color=edge)
            if body:
                ax.text(x + w / 2, y + h - 0.27, body, ha="center", va="top", fontsize=body_size,
                        linespacing=1.25, color="#222222")

        def arrow(x0, y0, x1, y1, color="#333333", ls="-", cs="arc3"):
            ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                         lw=1.0, color=color, ls=ls, connectionstyle=cs,
                                         shrinkA=0, shrinkB=0))

        # ---------------- Panel A: feature extraction ----------------
        ax.text(0.10, H - 0.12, "A", fontsize=11, fontweight="bold", va="top")
        ax.text(0.35, H - 0.14, "Feature extraction (no class labels used)", fontsize=8.5,
                fontweight="bold", va="top")

        bw, bh, gap = 1.58, 0.82, 0.17
        x0 = 0.25
        row1_y, row2_y = H - 1.20, H - 2.32
        row1 = [
            ("Raw EEG", "OpenNeuro ds004504\n19 channels (10–20), 500 Hz\neyes-closed resting state\n65 subjects",
             C_DATA),
            ("Filtering", "zero-phase FIR band-pass\n0.5–45 Hz\n+ zero-phase FIR\n50 Hz notch", C_PROC),
            ("Re-referencing", "average reference\n(from linked earlobes)", C_PROC),
            ("Windowing", "20-s non-overlapping windows\n2-s buffer on each side\n(cropped after the transform)",
             C_PROC),
        ]
        row2 = [
            ("Wavelet transform", "complex Morlet, PyWavelets\ncmor5-0.8125 (≈ 8 cycles)\n5 bands × 30 "
             "frequencies\nphase = angle, amp. = modulus", C_PROC),
            ("Per-channel PAC", "Tort algorithm, 18 phase bins\nper-channel PAC for\n9 phase–amplitude "
             "band pairs\n30 × 30 PAC matrix per pair", C_PROC),
            ("Channel averaging", "mean over 19 channels\nPAC → GPAC", C_PROC),
            ("Pooling + aggregation", "6 × 6 blocks: mean and SD\n72 features × 9 pairs = 648\nper window; "
             "subject median\nover windows", C_PROC),
        ]
        for i, (t, b, c) in enumerate(row1):
            x = x0 + i * (bw + gap)
            box(x, row1_y, bw, bh, t, b, c)
            if i:
                arrow(x - gap, row1_y + bh / 2, x, row1_y + bh / 2)
        for i, (t, b, c) in enumerate(row2):
            x = x0 + i * (bw + gap)
            box(x, row2_y, bw, bh, t, b, c)
            if i:
                arrow(x - gap, row2_y + bh / 2, x, row2_y + bh / 2)
        # row 1 end -> row 2 start
        xe = x0 + 3 * (bw + gap) + bw / 2
        ax.plot([xe, xe], [row1_y, row1_y - 0.14], color="#333333", lw=1.0)
        ax.plot([xe, x0 + bw / 2], [row1_y - 0.14, row1_y - 0.14], color="#333333", lw=1.0)
        arrow(x0 + bw / 2, row1_y - 0.14, x0 + bw / 2, row2_y + bh)

        # output of panel A
        out_y = row2_y - 0.42
        ax.text(W / 2, out_y + 0.12,
                "Output: one 648-feature GPAC vector per subject (strength = block mean, variability = block SD)",
                ha="center", va="center", fontsize=6.8, style="italic", color="#1F4E79")
        arrow(x0 + 3 * (bw + gap) + bw / 2, row2_y, x0 + 3 * (bw + gap) + bw / 2, out_y + 0.24)

        # ---------------- Panel B: nested evaluation ----------------
        pb_top = out_y - 0.12
        ax.plot([0.2, W - 0.2], [pb_top, pb_top], color="#BBBBBB", lw=0.6)
        ax.text(0.10, pb_top - 0.08, "B", fontsize=11, fontweight="bold", va="top")
        ax.text(0.35, pb_top - 0.10,
                "Nested leave-one-subject-out (LOSO) evaluation on the 63 development subjects",
                fontsize=8.5, fontweight="bold", va="top")

        oy = 0.45
        oh = pb_top - 0.42 - oy
        ox, ow = 1.55, 3.95
        mid = oy + oh / 2

        box(0.25, mid - 0.45, 1.10, 0.90, "63 development\nsubjects", "\n35 AD, 28 HC", C_DATA, title_size=7)
        arrow(1.35, mid, ox, mid)

        ax.add_patch(FancyBboxPatch((ox, oy), ow, oh, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec="#1F4E79", lw=1.1))
        ax.text(ox + 0.10, oy + oh - 0.07, "Outer loop: repeated for each of the 63 subjects",
                fontsize=7, fontweight="bold", color="#1F4E79", va="top")
        ax.text(ox + 0.10, oy + oh - 0.25, "training set = 62 subjects; test = the 1 left-out subject",
                fontsize=6.2, color="#333333", va="top")

        ix, iw = ox + 0.10, 2.15
        iy, ih = oy + 0.10, oh - 0.50
        ax.add_patch(FancyBboxPatch((ix, iy), iw, ih, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc=C_FIT[0], ec=C_FIT[1], lw=1.0))
        ax.text(ix + iw / 2, iy + ih - 0.06, "Fitted on the training set only",
                ha="center", va="top", fontsize=7, fontweight="bold", color=C_FIT[1])
        ax.text(ix + iw / 2, iy + ih - 0.23, "(inner stratified 5-fold cross-validation)",
                ha="center", va="top", fontsize=5.9, color=C_FIT[1])
        steps = [
            ("① Feature ranking: depth-2 Random\n     Forest, impurity importance", 0.36),
            ("② Number of features k (20–30)", 0.24),
            ("③ Tree depth (2–8)", 0.24),
            ("④ Decision threshold (Youden, inner\n     out-of-fold predictions)", 0.36),
        ]
        sy = iy + ih - 0.45
        for txt, step in steps:
            ax.text(ix + 0.08, sy, txt, ha="left", va="top", fontsize=6.2, color="#222222", linespacing=1.15)
            sy -= step
        ax.text(ix + iw / 2, iy + 0.05, "② and ③ are chosen jointly by inner AUC",
                ha="center", va="bottom", fontsize=5.8, style="italic", color=C_FIT[1])

        fx = ix + iw + 0.18
        fw = ox + ow - fx - 0.10
        fh = (ih - 0.25) / 2
        box(fx, iy + fh + 0.25, fw, fh, "Final fit",
            "rank on the 62\nsubjects, keep top k;\nRandom Forest,\n100 trees, chosen\ndepth",
            C_PROC, title_size=6.9, body_size=5.8)
        box(fx, iy, fw, fh, "Predict", "P(AD) for the\nleft-out subject;\napply the\nthreshold", C_PROC,
            title_size=6.9, body_size=5.8)
        arrow(ix + iw, iy + fh + 0.25 + fh / 2, fx, iy + fh + 0.25 + fh / 2)
        arrow(fx + fw / 2, iy + fh + 0.25, fx + fw / 2, iy + fh)

        ex = ox + ow + 0.20
        ew = W - ex - 0.15
        eh = oh / 2 - 0.08
        box(ex, oy + oh - eh, ew, eh, "Pooled evaluation",
            "63 out-of-fold\npredictions\nAUC, bootstrap 95% CI;\nnested-threshold\naccuracy, F1,\n"
            "sensitivity, specificity",
            C_OUT, title_size=7, body_size=5.9)
        arrow(fx + fw, iy + fh / 2, ex, oy + oh - eh / 2, cs="arc3,rad=0.15")

        box(ex, oy, ew, eh, "2 held-out subjects",
            "sub-014, sub-038\nnot used to fit or rank\nany model; the search\nrun on all 63 subjects\nis applied "
            "once as a\nsanity check (no inference)",
            C_DATA, ls="--", title_size=6.9, body_size=5.6)

        # legend
        ly = 0.17
        for i, (lab, c) in enumerate([("data", C_DATA), ("fixed processing (label-free)", C_PROC),
                                      ("fitted inside each training set (uses labels)", C_FIT),
                                      ("evaluation", C_OUT)]):
            lx = 0.30 + [0, 0.75, 2.75, 5.55][i]
            ax.add_patch(FancyBboxPatch((lx, ly - 0.05), 0.16, 0.10, boxstyle="round,pad=0.01",
                                        fc=c[0], ec=c[1], lw=0.8))
            ax.text(lx + 0.22, ly, lab, va="center", fontsize=6.2)

        paths = [out_dir / "workflow.png", out_dir / "workflow.pdf"]
        fig.savefig(paths[0], dpi=600)
        fig.savefig(paths[1])
        plt.close(fig)
    return paths


# ======================================================================================= filter response figure
def make_filter(out_dir: Path, fif_dir: Path) -> tuple[list[Path], dict]:
    table = preprocessing.filter_response_table()
    fif = Path(fif_dir) / f"{FIF_HEADER_SUBJECT}_preprocessed_raw.fif"
    table["fif_header"] = preprocessing.fif_filter_header(fif) if fif.exists() else None
    vals = preprocessing.filter_figure_values()
    f, H_bp, H_all, _ = preprocessing.combined_response()
    db = preprocessing.gain_db

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7}):
        fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.3), constrained_layout=True)
        shade = dict(color="#DCE9F5", zorder=0)

        ax = axs[0]
        ax.axvspan(1, 45, **shade, label="analysed range (1–45 Hz)")
        ax.plot(f, db(H_bp), color="#1F4E79", lw=1.0, label="band-pass 0.5–45 Hz")
        ax.plot(f, db(H_all), color="#B35900", lw=0.8, ls="--", label="band-pass + 50 Hz notch")
        ax.set_xlim(0, 80); ax.set_ylim(-80, 5)
        ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Gain (dB)")
        ax.set_title("(a) Magnitude response", fontsize=7.5)
        ax.legend(fontsize=5.6, loc="lower left", frameon=False)

        ax = axs[1]
        ax.axvspan(1, 45, **shade)
        ax.plot(f, db(H_bp), color="#1F4E79", lw=1.0)
        ax.plot(f, db(H_all), color="#B35900", lw=0.8, ls="--")
        ax.axhline(0, color="#888888", lw=0.5)
        ax.set_xlim(0, 60); ax.set_ylim(-0.2, 0.1)
        ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Gain (dB)")
        ax.set_title("(b) Passband detail", fontsize=7.5)
        ax.text(23, -0.17,
                f"1–45 Hz: {vals['passband_1_45_all_db_min']:+.3f} to {vals['passband_1_45_all_db_max']:+.3f} dB",
                ha="center", fontsize=5.8)

        ax = axs[2]
        sel = (f >= 0.25) & (f <= 48)
        ax.axvspan(1, 45, **shade)
        ax.plot(f[sel], np.angle(H_all[sel]), color="#38761D", lw=0.8)
        ax.set_xlim(0, 50); ax.set_ylim(-1e-11, 1e-11)
        ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Phase (rad)")
        ax.set_title("(c) Phase response (zero-phase)", fontsize=7.5)
        ax.text(25, 7e-12, f"|phase| < {vals['max_abs_phase_rad_0p25_48']:.0e} rad, 0.25–48 Hz", ha="center",
                fontsize=5.8)

        paths = [out_dir / "filter_response.png", out_dir / "filter_response.pdf"]
        fig.savefig(paths[0], dpi=600)
        fig.savefig(paths[1])
        plt.close(fig)
    return paths, dict(filter_response=table, filter_figure_values=vals)


# ========================================================================================================= main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default=",".join(FIGURES), help=f"comma-separated subset of {FIGURES}")
    ap.add_argument("--out-dir", type=Path, default=config.FIGURES_DIR, help="figure folder (default figures/)")
    ap.add_argument("--fif-dir", type=Path, default=config.FIF_DIR, help="preprocessed .fif files (header only)")
    ap.add_argument("--out", type=Path, default=None, help="JSON output (default results/make_figures.json)")
    ap.add_argument("--quick", action="store_true",
                    help="accepted for interface consistency with the analysis scripts; no effect (all figures are "
                         "deterministic and fast)")
    a = ap.parse_args(argv)
    which = [w.strip() for w in a.only.split(",") if w.strip()]
    bad = set(which) - set(FIGURES)
    if bad:
        ap.error(f"unknown figure(s): {sorted(bad)}")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    out = dict(script="make_figures", versions=versions(), figures={})
    t0 = time.time()
    if "workflow" in which:
        out["figures"]["workflow"] = [_rel(p) for p in make_workflow(a.out_dir)]
    if "filter" in which:
        paths, rec = make_filter(a.out_dir, a.fif_dir)
        out["figures"]["filter"] = [_rel(p) for p in paths]
        out.update(rec)
    out["runtime_s"] = round(time.time() - t0, 1)

    path = a.out or (config.RESULTS_DIR / "make_figures.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print("wrote", _rel(path), "and", ", ".join(p for v in out["figures"].values() for p in v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
