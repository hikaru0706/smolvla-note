"""本文の図（SVG）を src/fig/ に書き出す。python3 tools/figs.py"""
import pathlib

FIG = pathlib.Path(__file__).resolve().parents[1] / 'src/fig'
FIG.mkdir(exist_ok=True)

DEFS = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" style="fill:var(--ink)"/></marker>'
        '<marker id="ahs" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" style="fill:var(--shu)"/></marker></defs>')


def t(x, y, s, size=12, anchor='start', cls='', weight=''):
    c = f' class="{cls}"' if cls else ''
    w = f' font-weight="{weight}"' if weight else ''
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}"{c}{w}>{s}</text>'


def box(x, y, w, h, cls='bx'):
    return f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}"/>'


def arch():
    o = [f'<svg viewBox="0 0 720 430" role="img" aria-label="SmolVLA の全体図">', DEFS]
    o += [t(56, 20, '入力', 13, 'middle', weight='700'), t(232, 20, '画像と文と状態をトークンに', 13, 'middle', weight='700'),
          t(325, 20, '', 13), t(400, 20, 'VLM', 13, 'middle', weight='700'),
          t(520, 20, '行動の専門家', 13, 'middle', weight='700'), t(655, 20, '出力', 13, 'middle', weight='700')]
    ins = [(40, '前のカメラ', '3×256×256'), (96, '手首カメラ', '3×256×256'), (176, '指示の文', '≤48 トークン'), (246, '状態', '8（32 に詰める）')]
    for y, a, b in ins:
        o += [box(8, y, 96, 44), t(56, y + 18, a, 12, 'middle'), t(56, y + 35, b, 10, 'middle', 'mono')]
    o += [box(126, 40, 120, 100), t(186, 58, 'SigLIP 12 層', 12, 'middle'), t(186, 74, '512×512 に広げて', 10.5, 'middle'),
          t(186, 89, '1024 パッチ×768', 10, 'middle', 'mono'), t(186, 108, 'ピクセルシャッフル', 10.5, 'middle'),
          t(186, 124, '→ 64 トークン×2 枚', 10.5, 'middle', 'shu')]
    o += [box(126, 176, 120, 44), t(186, 194, '語の埋め込み', 11.5, 'middle'), t(186, 211, '×√960', 10, 'middle', 'mono')]
    o += [box(126, 246, 120, 44), t(186, 264, '線形 32→960', 11.5, 'middle'), t(186, 281, '→ 1 トークン', 10.5, 'middle', 'shu')]
    for y in (62, 118):
        o.append(f'<path class="ar" d="M104,{y} L124,{y if y < 100 else 118}"/>')
    o += ['<path class="ar" d="M104,198 L124,198"/>', '<path class="ar" d="M104,268 L124,268"/>']
    # VLM 16 層（下が 1 層目）
    x0, w0 = 300, 104
    ys = [296 - i * 16 for i in range(16)]
    for i, y in enumerate(ys):
        o.append(f'<rect class="bx" x="{x0}" y="{y - 12}" width="{w0}" height="12"/>')
    o += [t(x0 + w0 / 2, ys[0] - 2.5, '1 層目', 9, 'middle'), t(x0 + w0 / 2, ys[15] - 2.5, '16 層目', 9, 'middle')]
    for y in (90, 198, 268):
        o.append(f'<path class="ar" d="M246,{y} C270,{y} 276,{y} 298,{y}"/>')
    o += [t(268, 314, '前置き 177 トークン', 10.5, 'middle'), t(268, 328, '（64＋64＋48＋1）', 10, 'middle', 'mono')]
    o += [f'<rect x="{x0}" y="342" width="{w0}" height="38" style="fill:none;stroke:var(--muted);stroke-dasharray:4 3"/>',
          t(x0 + w0 / 2, 357, '17〜32 層目', 10.5, 'middle'), t(x0 + w0 / 2, 372, '読み込んだあと捨てる', 10, 'middle')]
    # 専門家 16 層
    x1, w1 = 462, 116
    for i, y in enumerate(ys):
        cls = 'bxa' if i % 2 == 0 else 'bxs'
        o.append(f'<rect class="{cls}" x="{x1}" y="{y - 12}" width="{w1}" height="12"/>')
        lab = '自己注意' if i % 2 == 0 else '交差注意'
        o.append(t(x1 + w1 / 2, y - 2.5, lab, 8.5, 'middle'))
        o.append(f'<path class="{"ar" if i % 2 == 0 else "ars"}" d="M{x0 + w0},{y - 6} L{x1 - 2},{y - 6}"/>')
    o += [t(433, 36, 'K・V', 10, 'middle', 'mono'), t(433, 312, '層ごとに', 10, 'middle'), t(433, 326, '渡す', 10, 'middle')]
    o += [box(x1, 342, w1, 44), t(x1 + w1 / 2, 360, '雑音の行動 x_τ と τ', 11, 'middle'), t(x1 + w1 / 2, 377, '50×32', 10, 'middle', 'mono'),
          f'<path class="ar" d="M{x1 + w1 / 2},342 L{x1 + w1 / 2},300"/>']
    o += [t(x1 + w1 / 2, 404, '幅 720（VLM の 0.75 倍）', 10.5, 'middle'), t(x1 + w1 / 2, 420, '合わせて 99.8M', 10.5, 'middle', 'shu')]
    # 出力
    o += [box(604, 40, 108, 44), t(658, 58, '速度 v', 12, 'middle'), t(658, 75, '50×32', 10, 'middle', 'mono'),
          f'<path class="ar" d="M{x1 + w1},40 C592,40 592,62 602,62"/>']
    o += [box(604, 118, 108, 58), t(658, 137, 'オイラー法', 12, 'middle'), t(658, 153, 'x ← x − 0.1·v', 10, 'middle', 'mono'),
          t(658, 168, '10 回くり返す', 10, 'middle'), '<path class="ar" d="M658,84 L658,116"/>']
    o += ['<path class="ars" d="M604,168 C593,168 593,178 593,196 L593,334 C593,354 590,364 582,364"/>', t(600, 300, 'x を戻して', 10, cls='shu'), t(600, 314, 'もう 1 歩', 10, cls='shu')]
    o += [box(604, 210, 108, 58), t(658, 229, '行動の塊', 12, 'middle', weight='700'), t(658, 245, '50 歩×7', 10, 'middle', 'mono'),
          t(658, 260, '（手先の移動・回転・指）', 9, 'middle'), '<path class="ar" d="M690,176 L690,208"/>']
    o.append('</svg>')
    return ''.join(o)


def mask():
    s = 1.25  # 1 トークンの幅（px）
    blocks = [('画像 1', 64, 1), ('画像 2', 64, 1), ('文', 13, 1), ('詰め物', 35, 0), ('状態', 1, 1), ('行動', 50, 1)]
    starts, pos = [], 0
    for _, n, _ in blocks:
        starts.append(pos)
        pos += n
    N = pos  # 227
    P = 177
    o = [f'<svg viewBox="0 0 720 400" role="img" aria-label="注意のマスク">']

    def panel(ox, oy, title, ca):
        g = [t(ox + N * s / 2, oy - 26, title, 12.5, 'middle', weight='700'),
             t(ox + N * s / 2, oy - 11, '横＝見られる側（キー）、縦＝見る側（クエリ）', 9.5, 'middle')]
        g.append(f'<rect x="{ox}" y="{oy}" width="{N * s}" height="{N * s}" style="fill:var(--paper);stroke:var(--ink);stroke-width:1"/>')
        vis = 'var(--ai)'
        pre_valid = [(0, 128), (128, 141)]  # 画像 2 枚と本物の文
        st = 176
        if not ca:
            # 画像と文：画像と本物の文を見る（前置きの中は双方向）
            for a, b in pre_valid:
                g.append(f'<rect x="{ox + 0}" y="{oy + a * s}" width="{141 * s}" height="{(b - a) * s}" style="fill:{vis};opacity:.55"/>')
            # 状態：前置きの本物と自分
            g.append(f'<rect x="{ox}" y="{oy + st * s}" width="{141 * s}" height="{s}" style="fill:{vis};opacity:.55"/>')
            g.append(f'<rect x="{ox + st * s}" y="{oy + st * s}" width="{s}" height="{s}" style="fill:{vis};opacity:.55"/>')
        # 行動の行
        ay = oy + P * s
        g.append(f'<rect x="{ox}" y="{ay}" width="{141 * s}" height="{50 * s}" style="fill:var(--shu);opacity:.6"/>')
        if not ca:
            g.append(f'<rect x="{ox + st * s}" y="{ay}" width="{s}" height="{50 * s}" style="fill:var(--shu);opacity:.6"/>')
            x = ox + P * s
            g.append(f'<path d="M{x},{ay} L{x + s},{ay} L{x + 50 * s},{ay + 49 * s} L{x + 50 * s},{ay + 50 * s} L{x},{ay + 50 * s} z" style="fill:var(--shu);opacity:.6"/>')
        else:
            g.append(f'<rect x="{ox + st * s}" y="{ay}" width="{s}" height="{50 * s}" style="fill:var(--shu);opacity:.6"/>')
            g.append(f'<rect x="{ox}" y="{oy}" width="{N * s}" height="{P * s}" style="fill:var(--paper2);opacity:.9"/>')
            g.append(t(ox + N * s / 2, oy + P * s / 2 - 6, 'この層では VLM の側は', 10.5, 'middle'))
            g.append(t(ox + N * s / 2, oy + P * s / 2 + 10, 'ふつうの自己注意（左と同じ）', 10.5, 'middle'))
        # 区切り線と目盛
        for (name, n, _), a in zip(blocks, starts):
            if a:
                g.append(f'<line x1="{ox + a * s}" y1="{oy}" x2="{ox + a * s}" y2="{oy + N * s}" style="stroke:var(--muted);stroke-width:.6;stroke-dasharray:2 2"/>')
                g.append(f'<line x1="{ox}" y1="{oy + a * s}" x2="{ox + N * s}" y2="{oy + a * s}" style="stroke:var(--muted);stroke-width:.6;stroke-dasharray:2 2"/>')
        return g

    for (name, n, _), a in zip(blocks, starts):
        if n >= 13:
            o.append(t(6, 40 + (a + n / 2) * s + 4, name, 10))
    o += panel(70, 40, '自己注意の層（1・3・…・15 層目）', False)
    o += panel(70 + N * s + 60, 40, '交差注意の層（2・4・…・16 層目）', True)
    yb = 40 + N * s + 18
    o += [f'<rect x="70" y="{yb - 9}" width="12" height="10" style="fill:var(--ai);opacity:.55"/>', t(88, yb, 'VLM のトークンが見る先', 10.5),
          f'<rect x="250" y="{yb - 9}" width="12" height="10" style="fill:var(--shu);opacity:.6"/>', t(268, yb, '行動のトークンが見る先（専門家）', 10.5),
          t(70, yb + 18, '詰め物（文の空き 35 トークン）と、その行・列はどこからも見ない。行動どうしは自己注意の層でだけ、自分より前の行動を見る。', 10)]
    o.append('</svg>')
    return ''.join(o).replace('viewBox="0 0 720 400"', f'viewBox="0 0 {int(70 + 2 * N * s + 60 + 10)} {int(yb + 30)}"')


def shuffle():
    o = [f'<svg viewBox="0 0 720 250" role="img" aria-label="ピクセルシャッフル">', DEFS]
    c = 6
    ox, oy = 20, 34
    o.append(t(ox + 16 * c, 22, 'SigLIP の出力：32×32 パッチ×768', 12, 'middle', weight='700'))
    for i in range(33):
        w = 1.1 if i % 4 == 0 else .35
        o.append(f'<line x1="{ox + i * c}" y1="{oy}" x2="{ox + i * c}" y2="{oy + 32 * c}" style="stroke:var(--ink);stroke-width:{w}"/>')
        o.append(f'<line x1="{ox}" y1="{oy + i * c}" x2="{ox + 32 * c}" y2="{oy + i * c}" style="stroke:var(--ink);stroke-width:{w}"/>')
    hb, wb = 2, 5
    o.append(f'<rect x="{ox + wb * 4 * c}" y="{oy + hb * 4 * c}" width="{4 * c}" height="{4 * c}" style="fill:var(--shu);opacity:.65"/>')
    o += [t(ox + 16 * c, oy + 32 * c + 18, '16×16 画素で 1 パッチ（512÷16＝32）', 10.5, 'middle')]
    o += ['<path class="ars" d="M232,130 L330,130"/>', t(281, 108, '4×4 の 16 パッチを', 11, 'middle'), t(281, 122, '1 本に並べる', 11, 'middle'),
          t(281, 150, '768×16＝12,288', 10.5, 'middle', 'mono'), t(281, 166, '→ 線形で 960', 10.5, 'middle', 'mono')]
    C = 24
    ox2 = 350
    o.append(t(ox2 + 4 * C, 22, '64 トークン×960（8×8）', 12, 'middle', weight='700'))
    for i in range(9):
        o.append(f'<line x1="{ox2 + i * C}" y1="{oy}" x2="{ox2 + i * C}" y2="{oy + 8 * C}" style="stroke:var(--ink);stroke-width:1"/>')
        o.append(f'<line x1="{ox2}" y1="{oy + i * C}" x2="{ox2 + 8 * C}" y2="{oy + i * C}" style="stroke:var(--ink);stroke-width:1"/>')
    o.append(f'<rect x="{ox2 + wb * C}" y="{oy + hb * C}" width="{C}" height="{C}" style="fill:var(--shu);opacity:.65"/>')
    o.append(t(ox2 + wb * C + C / 2, oy + hb * C + 16, str(hb * 8 + wb), 10, 'middle', 'mono'))
    o += [t(ox2 + 4 * C, oy + 8 * C + 18, 'トークンの番号＝行のかたまり×8＋列のかたまり', 10.5, 'middle')]
    o += [t(570, 60, '空間の解像度は 1/4 に', 11.5), t(570, 78, '落ちるが、情報は', 11.5), t(570, 96, '捨てずにチャネルへ', 11.5),
          t(570, 114, '移す（16 倍の幅）。', 11.5), t(570, 146, '画像 1 枚が', 11.5), t(570, 164, '1024 → 64 トークン。', 11.5, cls='shu'),
          t(570, 182, '注意の計算は', 11.5), t(570, 200, '(1024/64)² = 256 分の 1。', 11.5)]
    o.append('</svg>')
    return ''.join(o)


if __name__ == '__main__':
    (FIG / 'arch.svg').write_text(arch())
    (FIG / 'mask.svg').write_text(mask())
    (FIG / 'shuffle.svg').write_text(shuffle())
    print('wrote', [p.name for p in FIG.iterdir()])
