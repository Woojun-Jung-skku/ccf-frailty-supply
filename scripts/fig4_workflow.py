"""Fig. 4 (research framework, Section 3.1): a box workflow in the paper-figure-style rules - white boxes, black square
borders, one bold title + one grey line per box, stage titles with an underline, -|> arrows, one panel, no panel letters.
Emphasis by border weight only (the system-analysis box).
Version 2.0 of the paper: two information sources in Stage 1 (trade records and publication records) feed the candidate
common-cause structures of Stage 2; the model is fitted under each structure in Stage 3 (lunar calendar as a covariate);
Stage 4 reports intervals over parameters and structures.
Version 2.2: model F (15), which fuses the two sources in one likelihood, joins the candidate structures, and the
intervals of Stage 4 also run over its origin share omega."""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys
sys.path.insert(0, f'{SP_ROOT}/scripts')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import figstyle as fs

OUT = f'{SP_ROOT}/work/figs_v2/fig4_workflow'
fs.apply(base=9)
W, H = 180, 62
FH, FT, FSUB = 9.0, 8.3, 7.3
BH = 11.5                                       # box height
GAPS = [3.0, 7.0, 3.0]                          # gaps between columns 0-1, 1-2 (merge connector), 2-3
X0 = 5.0
BW = (176.0 - X0 - sum(GAPS)) / 4               # box width -> right edge at 176 mm
XC = [X0, X0 + BW + GAPS[0], X0 + 2 * BW + GAPS[0] + GAPS[1], X0 + 3 * BW + sum(GAPS)]
SUB_GAP = 2.5                                   # gap between the two source rows of Stage 1
Y_R2 = 2.0                                      # bottom of the row-2 boxes
Y_LOW = Y_R2 + BH + 14.0                        # bottom of the lower Stage 1 box
Y_UP = Y_LOW + BH + SUB_GAP                     # bottom of the upper Stage 1 box
Y_MID = (Y_LOW + Y_UP + BH) / 2 - BH / 2        # bottom of the Stage 2 boxes (centred on the two source rows)
HEAD_DY = 5.2                                   # stage title above the boxes
fig, ax = fs.canvas(W, H)
TEXTS = []


def T(x, y, s, **kw):
    t = fs.txt(ax, x, y, s, **kw); TEXTS.append(t); return t


def box(col, y, title, sub, strong=False):
    x = XC[col]
    ax.add_patch(Rectangle((x, y), BW, BH, fc='white', ec=fs.INK, lw=1.6 if strong else 0.8, zorder=2))
    T(x + BW / 2, y + BH / 2 + 2.1, title, fs=FT, c=fs.INK, w='bold', ha='center')
    T(x + BW / 2, y + BH / 2 - 2.3, sub, fs=FSUB, c=fs.GREY, ha='center')
    return x, y


def stage(cols, y_top, label):
    x0 = XC[cols[0]]; x1 = XC[cols[1]] + BW
    y = y_top + HEAD_DY
    T(x0, y, label, fs=FH, c=fs.INK, w='bold', ha='left', va='center')
    fs.hline(ax, x0, x1, y - 2.6, c=fs.DARK, lw=0.6)


def arrow(p, q, lw=0.8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=lw, color=fs.INK, shrinkA=0, shrinkB=0, zorder=3))


def line(xs, ys):
    ax.plot(xs, ys, color=fs.INK, lw=0.8, solid_capstyle='butt', solid_joinstyle='miter', zorder=3)


# row 1: two sources (Stage 1) and the structures (Stage 2)
stage((0, 1), Y_UP + BH, 'Stage 1  Data')
stage((2, 3), Y_UP + BH, 'Stage 2  Structure')
b1 = box(0, Y_UP, 'Trade records', 'UN Comtrade, monthly imports')
b2 = box(1, Y_UP, 'Streams and onsets', 'flow falls below half its median')
b1p = box(0, Y_LOW, 'Publication records', 'OpenAlex titles and abstracts')
b2p = box(1, Y_LOW, 'Association of inputs', 'co-mention; technology clusters')
b3 = box(2, Y_MID, 'Candidate structures', r'origin; origin $\times$ cluster; fused')
b4 = box(3, Y_MID, 'Supply structure', r'inputs, sources, shares $\rightarrow$ $\varphi$')
# row 2: inference (Stage 3) and decisions (Stage 4)
stage((0, 1), Y_R2 + BH, 'Stage 3  Inference')
stage((2, 3), Y_R2 + BH, 'Stage 4  System decisions')
b5 = box(0, Y_R2, 'Estimation by structure', 'profile likelihood (12); calendar')
b6 = box(1, Y_R2, 'Identification and pattern', 'pair rule (13); weights (14)')
b7 = box(2, Y_R2, 'Reliability and importance', r'exact (7) or pairwise (10); $I_g$, $\Delta_i$', strong=True)
b8 = box(3, Y_R2, 'Interval outputs', r'ranges over $\Theta_s$, $\omega$, structures')
# straight arrows between consecutive boxes
for a, b in [(b1, b2), (b1p, b2p), (b3, b4), (b5, b6), (b6, b7), (b7, b8)]:
    arrow((a[0] + BW, a[1] + BH / 2), (b[0], b[1] + BH / 2))
# merge connector: both Stage 1 outputs join and enter the candidate structures
xj = XC[1] + BW + GAPS[1] / 2
y_in = Y_MID + BH / 2
line([XC[1] + BW, xj, xj], [Y_UP + BH / 2, Y_UP + BH / 2, y_in])
line([XC[1] + BW, xj, xj], [Y_LOW + BH / 2, Y_LOW + BH / 2, y_in])
arrow((xj, y_in), (XC[2], y_in))
# return path from the supply structure to the start of row 2
xm = b4[0] + BW / 2; ym = Y_LOW - 3.5; xl = 2.3; yl = Y_R2 + BH / 2
line([xm, xm, xl, xl], [Y_MID, ym, ym, yl])
arrow((xl, yl), (b5[0], yl), lw=0.8)
fs.save(fig, OUT)
print(fs.margins(OUT + '.png'))
# text width check against the box width
fig2 = plt.figure(figsize=(W * fs.MM, H * fs.MM)); ax2 = fig2.add_axes([0, 0, 1, 1]); ax2.set_xlim(0, W); ax2.set_ylim(0, H); ax2.axis('off')
r = fig2.canvas.get_renderer()
for t in TEXTS:
    t2 = ax2.text(*t.get_position(), t.get_text(), fontsize=t.get_fontsize(), weight=t.get_weight(), ha=t.get_ha(), va=t.get_va())
    bb = t2.get_window_extent(renderer=r); wmm = bb.width / fig2.dpi * 25.4
    if t.get_ha() == 'center' and wmm > BW - 2.0:
        print(f'TOO WIDE for box ({wmm:.1f} mm > {BW - 2.0:.1f}):', t.get_text())
print('box width (mm):', round(BW, 2), ' smallest text (pt):', min(t.get_fontsize() for t in TEXTS))
