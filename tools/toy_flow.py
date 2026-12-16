"""nagare.js と同じ計算（混合ガウスの最適な速度場とオイラー法）を Python で回して、本文の数字を出す。"""
import numpy as np


def vel(x, t, mus, ps, s):
    a = 1 - t
    sig2 = a * a * s * s + t * t
    c = a * s * s / sig2
    lw = np.stack([np.log(p) - ((x - a * m) ** 2).sum(-1) / (2 * sig2) for m, p in zip(mus, ps)], -1)
    w = np.exp(lw - lw.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
    ex = sum(w[:, [k]] * (m + c * (x - a * m)) for k, m in enumerate(mus))
    return (x - ex) / t


def run(n, pL=0.5, s=0.18, N=20000, seed=0):
    mus = [np.array([-1.3, 1.6]), np.array([1.3, 1.6])]
    x = np.random.default_rng(seed).standard_normal((N, 2))
    for k in range(n):
        t = 1 - k / n
        x = x - vel(x, t, mus, [pL, 1 - pL], s) / n
    ob = np.hypot(x[:, 0], x[:, 1] - 1.6) < 0.55
    return ob.mean(), ((~ob) & (x[:, 0] < 0)).mean(), ((~ob) & (x[:, 0] >= 0)).mean(), x


for n in (1, 2, 3, 5, 10, 20, 50):
    ob, L, R, x = run(n)
    # 山の中心からのずれ（障害物の外のもの）
    print(f'{n:2d} 歩: 障害物 {100*ob:5.1f}%  左 {100*L:5.1f}%  右 {100*R:5.1f}%  横の標準偏差 {x[:,0].std():.3f}')
ob, L, R, x = run(10, pL=0.8)
print('左 80% のとき 10 歩: 左', round(100 * L, 1), '右', round(100 * R, 1))
