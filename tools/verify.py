"""本文の手計算の数字を出す（標準ライブラリだけ）。tools/measure.json の実測と突き合わせる。
  python3 tools/verify.py
"""
import json
import math
import pathlib

M = json.loads((pathlib.Path(__file__).parent / 'measure.json').read_text())
P = M['params']

print('== パラメータ ==')
tot = M['total']
print('合計', f'{tot:,}')
for k in ('vision_encoder', 'connector', 'embed_tokens', 'text_layers', 'lm_head'):
    print(f'  {k:16s} {P[k]:>12,}  {100 * P[k] / tot:5.1f}%')
print('  専門家（層・投影・時刻の MLP）', f"{M['expert_total']:,}", f"{100 * M['expert_total'] / tot:.1f}%")
# 1 層の内訳（手計算）
d, kv, hd, ff = 960, 5, 64, 2560
text_layer = d * d + 2 * d * kv * hd + d * d + 3 * d * ff + 2 * d
assert text_layer == M['text_layer_one'], (text_layer, M['text_layer_one'])
e, eff = 720, 2048
sa = e * 15 * hd + 2 * e * kv * hd + 15 * hd * e + 3 * e * eff + 2 * e
ca = sa - 2 * e * kv * hd + 2 * (kv * hd) ** 2
assert sa == M['expert_sa_one'] and ca == M['expert_ca_one'], (sa, ca)
print('  VLM の 1 層', f'{text_layer:,}', ' 専門家の自己注意の層', f'{sa:,}', ' 交差注意の層', f'{ca:,}')
# 元の SmolVLM2-500M（32 層）
orig = P['vision_encoder'] + P['connector'] + P['embed_tokens'] + 32 * text_layer + d + P['lm_head']
print('元の SmolVLM2（32 層）', f'{orig:,}', ' 捨てた 16 層', f'{16 * text_layer:,}',
      ' 元 − 捨てた + 専門家 + 状態の投影 =', f"{orig - 16 * text_layer + M['expert_total'] + P['state_proj']:,}")
print('行動を作るのに使わない語彙の頭', f"{P['lm_head']:,}", f"{100 * P['lm_head'] / tot:.1f}%",
      ' 使う分', f"{tot - P['lm_head']:,}")
print('専門家の幅 0.75×960 =', 0.75 * 960, ' 中間 int(2*720/3)*4 を 256 の倍数に切り上げ =',
      256 * math.ceil(int(2 * 720 / 3) * 4 / 256))

print('\n== トークン ==')
patch = (512 // 16) ** 2
print('パッチ 32×32 =', patch, ' ピクセルシャッフル 4×4 → 1 枚', patch // 16, 'トークン、1 トークンの幅 768×16 =', 768 * 16)
prefix = 64 * 2 + 48 + 1
print('前置き 64×2 + 48 + 1 =', prefix, ' うち本物（文 13）', 64 * 2 + 13 + 1, ' 行動', 50)

print('\n== 計算量（積和×2、行列の掛け算だけ・概算） ==')
vis = 2 * P['vision_encoder'] * patch
vis_att = 12 * 2 * 2 * patch * patch * 768  # QK^T と AV
con = 2 * P['connector'] * 64
pre = 2 * (P['text_layers']) * prefix
pre_att = 16 * 2 * 2 * prefix * prefix * 15 * 64
exp1 = 2 * (M['expert_total'] - P['action_time_mlp'] - P['action_in_proj'] - P['action_out_proj']) * 50
exp_att = 8 * 2 * 2 * 50 * (prefix + 50) * 15 * 64 + 8 * 2 * 2 * 50 * prefix * 15 * 64
step = exp1 + exp_att + 2 * (P['action_time_mlp'] + P['action_in_proj'] + P['action_out_proj']) * 50
img = 2 * (vis + vis_att + con)
print(f'画像 2 枚（符号器＋つなぎ） {img / 1e9:6.1f} GFLOP')
print(f'前置き（VLM 16 層）        {(pre + pre_att) / 1e9:6.1f} GFLOP')
print(f'専門家 1 歩                {step / 1e9:6.1f} GFLOP  ×10 = {10 * step / 1e9:.1f}')
total = img + pre + pre_att + 10 * step
print(f'合計                       {total / 1e9:6.1f} GFLOP  画像の割合 {100 * img / total:.0f}%')
print(f'256×256 のまま入れたら画像は 1/4 強: {img / 4 / 1e9:.0f} GFLOP（位置埋め込みが 32×32 なので実際にはできない）')
print('KV キャッシュなしで前置きを 10 回計算したら前置きだけで', f'{10 * (pre + pre_att) / 1e9:.0f} GFLOP')

print('\n== 時刻の分布 τ = 0.999·Beta(1.5, 1) + 0.001（τ=1 が雑音） ==')
# Beta(1.5,1) の CDF は x^1.5
F = lambda x: x ** 1.5  # noqa: E731
for a in (0.5, 0.9):
    x = (a - 0.001) / 0.999
    print(f'P(τ > {a}) = {1 - F(x):.3f}')
print('平均', 0.999 * 1.5 / 2.5 + 0.001)
print('時刻の埋め込みの周期 4e-3〜4（360 本、等比）: 比', 4 / 4e-3, ' 公比', (1000) ** (1 / 359))

print('\n== 非同期推論の条件 g ≥ (E[ℓ]/Δt)/n ==')
for lat in (34, 130, 150, 300, 1100):  # 34・130 は RTX 5070（compile・そのまま）、1100 は CPU の実測
    for n in (10, 50):
        print(f'ℓ={lat:4d} ms, Δt=33.3 ms, n={n}: 必要な g ≥ {lat / (1000 / 30) / n:.3f}')
print('同期だと止まっている時間の割合 ℓ/(nΔt+ℓ): n=50, ℓ=150 ms →', round(150 / (50 * 1000 / 30 + 150), 3))
print('論文 図 5: 13.75 → 9.70 秒', round(1 - 9.70 / 13.75, 3), ' 60 秒で 9 → 19 個')

print('\n== データの量 ==')
print('10.6M フレーム ÷ 30 fps =', round(10.6e6 / 30 / 3600, 1), '時間（fps は論文に書いていないので仮定）')
print('π0 の 10,000 時間との比', round(10000 / (10.6e6 / 30 / 3600)))
print('1 エピソードの平均', round(10.6e6 / 22.9e3), 'フレーム')

print('\n== 論文の表の平均 ==')
rows = {'表6 CA': (87, 92, 83, 54), '表6 SA': (80, 94, 84, 40), '表6 CA+SA': (86, 99, 90, 67),
        '表8 N=32': (89, 94, 85, 53), '表9 ×0.75': (82, 89, 84, 55), '表9 ×0.50': (89, 94, 85, 53),
        '表10 回帰': (92, 85, 86, 38), '表2 SmolVLA 0.45B': (90, 96, 92, 71), '表13 50 歩': (54, 70, 58, 25)}
for k, v in rows.items():
    print(f'{k:18s} 平均 {sum(v) / 4:.2f}')

print('\n== 表の差はどのくらい確かか（LIBERO は 40 課題×10 回＝400 回） ==')
for p in (0.80, 0.775, 0.85):
    se = math.sqrt(p * (1 - p) / 400)
    print(f'成功率 {p:.3f}: 標準誤差 {100 * se:.1f} ポイント、2 つの差の標準誤差 {100 * math.sqrt(2) * se:.1f} ポイント')
print('掛け算に使う重み（語彙の頭と、引くだけの埋め込み表を除く）', f"{tot - 2 * P['lm_head']:,}")

print('\n== 時間の実測から（tools/timing*.json・profile.json） ==')
import json as _json, pathlib as _pl
_T = _pl.Path(__file__).parent
g = _json.loads((_T / 'timing.json').read_text())['results']
c = _json.loads((_T / 'timing_cpu.json').read_text())['results']
gc = _json.loads((_T / 'timing_compile.json').read_text())['results']
gc1 = _json.loads((_T / 'timing_compile_s1.json').read_text())['results']
pr = _json.loads((_T / 'profile.json').read_text())
s = {k: g[f'sample_actions_{k}']['p50'] for k in (1, 2, 5, 10, 20)}
b = (s[20] - s[1]) / 19
print(f'GPU そのまま：直線 {s[1] - b:.1f} ms + 1 歩 {b:.2f} ms、10→1 歩で {s[10] / s[1]:.2f} 倍')
print(f'GPU compile：10 歩 {gc["sample_actions_10"]["p50"]} ms、1 歩 {gc1["sample_actions_1"]["p50"]} ms、{gc["sample_actions_10"]["p50"] / gc1["sample_actions_1"]["p50"]:.2f} 倍、そのままの {s[10] / gc["sample_actions_10"]["p50"]:.2f} 倍速い')
print(f'CPU：10 歩 {c["sample_actions_10"]["p50"]} ms、1 歩 {c["sample_actions_1"]["p50"]} ms、{c["sample_actions_10"]["p50"] / c["sample_actions_1"]["p50"]:.2f} 倍、前置きの割合 {c["embed_prefix"]["p50"] / c["sample_actions_10"]["p50"]:.2f}')
k1, k10 = pr['steps_1'], pr['steps_10']
print(f'カーネル：10 歩で {k10["kernels"]} 個、GPU の計算 {k10["gpu_kernel_ms"]} ms（{k10["gpu_kernel_ms"] / s[10]:.2f}）、1 歩あたり {(k10["kernels"] - k1["kernels"]) / 9:.0f} 個・{(k10["gpu_kernel_ms"] - k1["gpu_kernel_ms"]) / 9:.2f} ms')
print(f'専門家の 10 歩の時間の割合（そのまま） {10 * g["denoise_step"]["p50"] / s[10]:.2f}、計算量の割合 {106.1 / 598.0:.2f}')
print(f'CPU の推論で止まらない g（n=50、30 fps）：10 歩 {c["sample_actions_10"]["p50"] / 1000 / (50 / 30):.2f}、1 歩 {c["sample_actions_1"]["p50"] / 1000 / (50 / 30):.2f}')
print(f'1 歩の計算だけの時間（60 TFLOPS として）：{10.6e9 / 61.7e12 * 1e3:.2f} ms')
