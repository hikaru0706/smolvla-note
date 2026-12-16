"""OG 画像の右に置く絵：指示を “butter” に変えて動かしたときの手先の道すじ（public/lab/kotoba.json）を最初の画面に描く。"""
import json
import pathlib

from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parents[2]
d = json.loads((ROOT / 'public/lab/kotoba.json').read_text())
run = next(r for r in d['runs'] if 'butter' in r['text'])
im = Image.open(ROOT / 'public/lab/kotoba_front.jpg').convert('RGB')
S = 1024
im = im.resize((S, S), Image.LANCZOS)
sc = S / 512
dr = ImageDraw.Draw(im)
pts = [(x * sc, y * sc) for x, y in run['path']]
dr.line(pts, fill=(0, 0, 0), width=14, joint='curve')
dr.line(pts, fill=(255, 211, 77), width=7, joint='curve')
for t, g in enumerate(run['grip']):
    if g > 0 and (t == 0 or run['grip'][t - 1] <= 0):
        x, y = pts[t + 1]
        dr.ellipse((x - 13, y - 13, x + 13, y + 13), fill=(255, 90, 60), outline=(0, 0, 0), width=3)
im.crop((60, 180, 900, 1020)).resize((480, 480), Image.LANCZOS).save(ROOT / 'tools/og/scene.png')
print('steps', run['steps'], run['success'])
