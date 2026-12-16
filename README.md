# SmolVLA を読む（smolvla-note）

SmolVLA（arXiv:2506.01844、Shukor ほか 2025）を、論文の式・公開の実装（LeRobot 0.7.1）・手元の実測（RTX 5070・Ryzen 7 7700）で読むサイト。各ページの節は「なぜ」の問いで立てる。

- 公開: https://smolvla-note.web.app （Firebase `fukuoka-cs-study` の Hosting サイト `smolvla-note`、相乗り）
- 使うのは論文・公開の LeRobot・公開の重み `lerobot/smolvla_libero`・自分の計測だけ。研究の実験（vla-bench の成功率や量子化の結果）は載せない。

## 作り

- `src/*.html` … 各ページの本文（1 行目と 2 行目のコメントが title と description）。`<!--include: fig/xxx.svg-->` で図を差し込む
- `src/_head.html` … 共通の head（フォント・KaTeX・マクロ \R \E \N \bA \bx \beps）
- `src/fig/*.svg` … `tools/figs.py` が書き出す図（全体図・注意のマスク・ピクセルシャッフル）
- `build.py` … `src` → `public`（ナビ・前後リンク・OGP、最後に ops の seo.py）。`--no-seo` で seo.py を飛ばす
- `public/lab/` … 実験のデータと JS（`nagare.js` フローのおもちゃ、`jikken.js` と `obj*.json`・`kotoba.json` 学習済みの重みの記録、`hidouki.js` 待ち行列）

## 数字を作り直す

Python は `~/personal/vla-bench/.venv`（LeRobot 0.7.1・LIBERO 入り）を `-I` で読むだけ。この venv とデータには何も入れない・書かない。重みとデータは vla-bench の HF のキャッシュから（`tools/common.py` がオフラインで読む）。GPU は他の仕事が走っていないときだけ。

- `tools/measure.py` → `tools/measure.json`（パラメータ数・形）
- `tools/verify.py` … 本文の手計算（パラメータ・トークン・計算量・時刻の分布・非同期の条件・表の平均と標準誤差・時間の実測からの比）を標準ライブラリで出す
- `tools/lab.py` → `public/lab/obj{0,40,90}.json`・`*_front.jpg`・`*_wrist.jpg`・`obj.json`（LIBERO-Object 課題 0 の 3 場面、8 つの雑音、10 歩の x_τ・x̂₀・道すじ・注意）
- `tools/rollout.py` → `public/lab/kotoba.json`・`kotoba_front.jpg`（指示の文を変えて閉ループで最後まで）
- `tools/timing.py [--compile [--steps 1]] [--cpu]` → `tools/timing*.json`、`tools/profile_step.py` → `tools/profile.json`
- `tools/toy_flow.py` … フローのおもちゃ（`nagare.js` と同じ計算）の数字
- `tools/og/scene.py` → `og.html` を headless Chrome で 1200×630 に撮って `public/og.png`

## 公開

```
python3 build.py
npx firebase-tools deploy --only hosting   # サンドボックスの外で
```
