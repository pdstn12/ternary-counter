"""The README's figures, light and dark, from the numbers in the paper's tables. No dependencies.
Usage, from the repository root: python research/figures/readme_figures.py"""
import math, os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'assets')
THEMES = dict(light=dict(bg='#ffffff', ink='#191919', sub='#666666', grid='#e4e4e4', us='#257de0', other='#b3b3b3', panel='#f6f6f6', whisk='#191919'),
              dark=dict(bg='#0d1117', ink='#efefef', sub='#9c9c9c', grid='#2c3138', us='#338ced', other='#6b6f76', panel='#171c23', whisk='#efefef'))
FONT = "system-ui,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
W = 880


class Svg:
    def __init__(s, h, c, title):
        s.h, s.c, s.e = h, c, [f'<title>{title}</title>', f'<rect width="{W}" height="{h}" fill="{c["bg"]}"/>']

    def text(s, x, y, t, size=13, fill='ink', anchor='start', weight=400, halo=False):
        t = str(t).replace('&', '&amp;').replace('<', '&lt;')
        h = f' stroke="{s.c["bg"]}" stroke-width="5" paint-order="stroke"' if halo else ''      # keeps rules from crossing the label
        s.e.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{s.c[fill]}" text-anchor="{anchor}" font-weight="{weight}"{h}>{t}</text>')

    def line(s, x1, y1, x2, y2, col='grid', w=1, extra=''):
        s.e.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{s.c[col]}" stroke-width="{w}" {extra}/>')

    def bar(s, x, y, w, h, col):                              # square at the baseline, rounded at the data end
        r = min(4, w)
        s.e.append(f'<path d="M{x:.1f} {y}h{w - r:.1f}a{r} {r} 0 0 1 {r} {r}v{h - 2 * r}a{r} {r} 0 0 1 {-r} {r}h{-(w - r):.1f}z" fill="{s.c[col]}"/>')

    def box(s, x, y, w, h, col, r=8, stroke=None):
        st = f' stroke="{s.c[stroke]}" stroke-width="1.5"' if stroke else ''
        s.e.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{s.c[col]}"{st}/>')

    def save(s, name, theme):
        body = '\n'.join(s.e)
        open(f'{OUT}/{name}-{theme}.svg', 'w', encoding='utf-8').write(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {s.h}" width="{W}" height="{s.h}" font-family="{FONT}" role="img">\n{body}\n</svg>\n')


def bars(s, x0, width, y0, rows, vmax, step=30, unit=''):
    """rows: (value or None, std or None, is_ours, note)."""
    s.line(x0, y0 - 6, x0, y0 + len(rows) * step - 6, 'grid', 1)
    for i, (v, sd, ours, note) in enumerate(rows):
        y = y0 + i * step
        if v is None:
            s.text(x0 + 8, y + 13, note, 12, 'sub'); continue
        w = width * v / vmax
        s.bar(x0, y, w, 18, 'us' if ours else 'other')
        end = w
        if sd:
            a, b = x0 + width * (v - sd) / vmax, x0 + width * (v + sd) / vmax
            for seg in ((a, y + 9, b, y + 9), (a, y + 5, a, y + 13), (b, y + 5, b, y + 13)):
                s.line(*seg, 'whisk', 1.25)
            end = b - x0
        s.text(x0 + end + 7, y + 13.5, f'{v:.1f}{unit}' + (f'  {note}' if note else ''), 12.5, 'ink', weight=600 if ours else 400)


def accuracy(c):
    """Table 1, mean and std over 3 seeds."""
    s = Svg(262, c, 'Task score after fine-tuning, three benchmarks')
    names = ['Before training', 'Counter (ours)', 'Stochastic rounding', 'Low-Rank Ternary Adapt.', 'QAT', 'LoRA merged to ternary']
    data = [('RTE, accuracy', 'TriLM 560M', [(51.3, 0), (63.4, 4.6), (64.7, 3.3), (61.1, 5.8), (50.8, 1.5), (51.3, 0)]),
            ('AG News, accuracy', 'TriLM 560M', [(28.0, 0), (87.7, .9), (86.5, 1.0), None, (84.3, .9), (28.0, 0)]),
            ('Tunisian sentiment, macro-F1', 'BitNet b1.58 2B', [(26.8, 0), (72.2, 1.1), (72.8, 1.1), (72.9, 2.3), (61.3, 2.8), (26.8, 0)])]
    for i, n in enumerate(names):
        s.text(172, 74 + i * 30 + 13.5, n, 13, 'ink', 'end', 600 if i == 1 else 400)
    for k, (t, m, vals) in enumerate(data):
        x = 184 + k * 234
        s.text(x, 24, t, 13.5, 'ink', weight=600); s.text(x, 43, m, 12, 'sub')
        bars(s, x, 168, 74, [(None, None, False, 'not run') if v is None else (v[0], v[1], i == 1, '') for i, v in enumerate(vals)], 100)
    return s


def changed(c):
    """Table 1, last column: share of weights that differ from the released model, log scale."""
    s = Svg(212, c, 'Share of weights changed by each method, log scale')
    names = ['Counter (ours)', 'Stochastic rounding', 'Low-Rank Ternary Adapt.']
    data = [('RTE', 'TriLM 560M', [.0037, 3.09, 6.9]), ('Tunisian sentiment', 'BitNet b1.58 2B', [.0079, .70, 10.2])]
    for i, n in enumerate(names):
        s.text(172, 74 + i * 32 + 5, n, 13, 'ink', 'end', 600 if i == 0 else 400)
    for k, (t, m, vals) in enumerate(data):
        x0, w = 196 + k * 350, 270
        X = lambda v: x0 + w * (math.log10(v) + 3) / 5
        s.text(x0, 24, t, 13.5, 'ink', weight=600); s.text(x0, 43, m, 12, 'sub')
        for d in range(-3, 3):
            s.line(X(10 ** d), 58, X(10 ** d), 160); s.text(X(10 ** d), 178, f'{10.0 ** d:g}%', 11.5, 'sub', 'middle')
        for i, v in enumerate(vals):
            y = 74 + i * 32
            s.e.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="6.5" fill="{c["us" if i == 0 else "other"]}" stroke="{c["bg"]}" stroke-width="2"/>')
            left = v > 1
            s.text(X(v) + (-12 if left else 12), y + 4.5, (f'{v:.2f}%' if .1 < v < 1 else f'{v:g}%'), 12.5, 'ink', 'end' if left else 'start', 600 if i == 0 else 400, True)
    s.text(196, 203, 'share of weights changed (log scale: each gridline is 10 times the one before)', 12, 'sub')
    return s


def controls(c):
    """Table 2d, TriLM 560M on RTE, 3 seeds, about the same number of changed weights in every trained row."""
    s = Svg(200, c, 'RTE accuracy at about the same number of changed weights')
    rows = [('Before training', 51.3, 0, False, None), ('Counter (ours)', 62.6, 4.0, True, '0.0034%'), ('Bop, float moving average', 63.1, 4.6, False, '0.0025%'),
            ('Stochastic rounding, matched', 50.9, .4, False, '0.0036%'), ('One-shot top-k', 47.3, 0, False, '0.0037%')]
    s.text(232, 22, 'RTE accuracy', 13.5, 'ink', weight=600); s.text(850, 22, 'weights changed', 12, 'sub', 'end')
    for i, (n, v, sd, o, ch) in enumerate(rows):
        s.text(220, 40 + i * 30 + 13.5, n, 13, 'ink', 'end', 600 if o else 400)
        s.text(850, 40 + i * 30 + 13.5, ch or 'none', 12.5, 'sub', 'end')
    bars(s, 232, 560, 40, [(v, sd, o, '') for _, v, sd, o, _ in rows], 100)
    return s


def memory(c):
    """Figure 3a of the paper: measured peaks of the version that keeps the training state on the GPU."""
    s = Svg(232, c, 'Peak GPU memory while fine-tuning, training state on the GPU')
    groups = [('TriLM 560M', [('Counter (ours)', 2.2, True), ('QAT, fp32 + AdamW', 9.1, False)]),
              ('BitNet b1.58 2B', [('Counter (ours)', 6.5, True), ('QAT, bf16 + 8-bit AdamW', 15.7, False), ('QAT, fp32 + AdamW', None, False)])]
    x0, w, y = 232, 590, 34
    X = lambda v: x0 + w * v / 42
    for v, t in ((16, '16 GB (T4)'), (40, '40 GB (A100)')):
        s.line(X(v), 24, X(v), 222, 'sub', 1, 'stroke-dasharray="3 4"'); s.text(X(v), 16, t, 11.5, 'sub', 'middle')
    for g, rows in groups:
        s.text(220, y + 10, g, 13, 'ink', 'end', 600); y += 20
        for n, v, o in rows:
            s.text(220, y + 13.5, n, 13, 'ink', 'end', 600 if o else 400)
            if v is None:
                s.text(x0 + 8, y + 13.5, 'out of memory on the 40 GB card', 12.5, 'ink', halo=True)
            else:
                s.bar(x0, y, X(v) - x0, 18, 'us' if o else 'other'); s.text(X(v) + 7, y + 13.5, f'{v} GB', 12.5, 'ink', weight=600 if o else 400, halo=True)
            y += 29
        y += 6
    return s


def flow(c):
    s = Svg(330, c, 'What stays in system RAM and what visits the GPU during training')
    s.e.append(f'<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="{c["sub"]}"/></marker></defs>')
    s.box(10, 10, 320, 310, 'panel', 12); s.box(550, 10, 320, 310, 'panel', 12)
    s.text(30, 40, 'System RAM', 16, 'ink', weight=600); s.text(30, 60, 'the whole training state, all the time', 12.5, 'sub')
    s.text(570, 40, 'GPU', 16, 'ink', weight=600); s.text(570, 60, 'only what is being computed now', 12.5, 'sub')
    for y, h, t, u, o in ((76, 100, 'int8 counters', '1 byte per weight', 1), (184, 58, '2-bit ternary weights', '0.25 byte per weight', 1), (250, 56, 'embedding and output head', 'fp16, frozen', 0)):
        s.box(30, y, 280, h, 'bg', 8, 'us' if o else 'grid')
        s.text(46, y + h / 2 - 3, t, 14, 'ink', weight=600); s.text(46, y + h / 2 + 16, u, 12.5, 'sub')
    for i, (t, u) in enumerate((('one matrix', 'unpacked to fp16 for its matmul'), ('its gradient', 'votes, then is dropped'),
                                ('activations', 'of the current batch'), ('one slice of the output head', 'for the loss'))):
        y = 76 + i * 58
        s.box(570, y, 280, 50, 'bg', 8, 'grid'); s.text(586, y + 21, t, 14, 'ink', weight=600); s.text(586, y + 39, u, 12.5, 'sub')
    for y, t, u, right in ((106, '1. forward and backward', 'one matrix at a time', 1), (184, '2. vote', 'a slice of counters', 1), (262, '3. write back', 'counters, and weights that moved', 0)):
        s.text(440, y - 10, t, 13, 'ink', 'middle', 600); s.text(440, y + 20, u, 12, 'sub', 'middle')
        a, b = (340, 540) if right else (540, 340)
        s.line(a, y, b, y, 'sub', 1.75, 'marker-end="url(#a)"')
    return s


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for theme, c in THEMES.items():
        for name, f in (('memory-flow', flow), ('accuracy', accuracy), ('weights-changed', changed), ('same-sparsity', controls), ('gpu-memory', memory)):
            f(c).save(name, theme)
