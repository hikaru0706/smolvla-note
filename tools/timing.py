"""公開の SmolVLA（LIBERO 用）の推論の時間を部品ごとに測って tools/timing.json に書く。

入力は LIBERO と同じ形（256×256 のカメラ 2 台・状態 8・文 48 トークンのうち 13 が本物）。中身は乱数で、時間は形で決まる。
  ~/personal/vla-bench/.venv/bin/python -I tools/timing.py            # GPU（重みのまま bf16）
  ~/personal/vla-bench/.venv/bin/python -I tools/timing.py --compile  # torch.compile（lerobot の既定 max-autotune）
  ~/personal/vla-bench/.venv/bin/python -I tools/timing.py --compile --steps 1  # 1 歩でコンパイルし直して測る
  ~/personal/vla-bench/.venv/bin/python -I tools/timing.py --cpu      # CPU
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, load_policy, say  # noqa: E402

import torch  # noqa: E402


def batch(dev):
    g = torch.Generator().manual_seed(0)
    b = {
        'observation.images.camera1': torch.rand(1, 3, 256, 256, generator=g),
        'observation.images.camera2': torch.rand(1, 3, 256, 256, generator=g),
        'observation.state': torch.randn(1, 8, generator=g),
        'observation.language.tokens': torch.randint(0, 49000, (1, 48), generator=g),
        'observation.language.attention_mask': torch.cat([torch.ones(1, 13), torch.zeros(1, 35)], 1).bool(),
    }
    return {k: v.to(dev) for k, v in b.items()}


def timeit(fn, dev, n, warm):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        if dev == 'cuda':
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if dev == 'cuda':
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    return dict(p50=round(statistics.median(ts), 3), p10=round(sorted(ts)[len(ts) // 10], 3),
                p90=round(sorted(ts)[len(ts) * 9 // 10], 3), n=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--compile', action='store_true')
    ap.add_argument('--steps', default='10', help='--compile のときに測る歩数（カンマ区切り）')
    args = ap.parse_args()
    dev = 'cpu' if args.cpu else 'cuda'
    over = {}
    if args.compile:
        over['compile_model'] = True
    policy, cfg = load_policy(dev, **over)
    m = policy.model
    b = batch(dev)
    n, warm = (5, 1) if dev == 'cpu' else (100, 20)
    if args.compile:
        warm = 3
    out = dict(device=torch.cuda.get_device_name() if dev == 'cuda' else 'cpu', torch=torch.__version__,
               threads=torch.get_num_threads(), compile=args.compile)
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    with torch.inference_mode():
        images, img_masks = policy.prepare_images(b)
        state = policy.prepare_state(b)
        lt, lm = b['observation.language.tokens'], b['observation.language.attention_mask']
        res = {}
        if not args.compile:
            res['prepare_images'] = timeit(lambda: policy.prepare_images(b), dev, n, warm)
            res['vision_1img'] = timeit(lambda: m.vlm_with_expert.embed_image(images[0]), dev, n, warm)
            res['embed_prefix'] = timeit(lambda: m.embed_prefix(images, img_masks, lt, lm, state=state), dev, n, warm)
            pe, ppm, pam = m.embed_prefix(images, img_masks, lt, lm, state=state)
            p2 = make_att_2d_masks(ppm, pam)
            pos = torch.cumsum(ppm, 1) - 1

            def prefill():
                return m.vlm_with_expert.forward(attention_mask=p2, position_ids=pos, past_key_values=None,
                                                 inputs_embeds=[pe, None], use_cache=True)[1]
            res['prefix_forward'] = timeit(prefill, dev, n, warm)
            past = prefill()
            x = torch.randn(1, 50, 32, device=dev)
            t1 = torch.ones(1, device=dev)
            res['denoise_step'] = timeit(lambda: m.denoise_step(prefix_pad_masks=ppm, past_key_values=past, x_t=x,
                                                                timestep=t1), dev, n, warm)
        for ns in ((1, 2, 5, 10, 20) if not args.compile else tuple(int(x) for x in args.steps.split(','))):
            m.config.num_steps = ns
            noise = torch.randn(1, 50, 32, device=dev)
            if args.compile:
                t = time.perf_counter()
                m.sample_actions(images, img_masks, lt, lm, state, noise=noise)
                if dev == 'cuda':
                    torch.cuda.synchronize()
                res[f'compile_first_call_s_{ns}'] = round(time.perf_counter() - t, 1)
            res[f'sample_actions_{ns}'] = timeit(lambda: m.sample_actions(images, img_masks, lt, lm, state, noise=noise),
                                                  dev, n, warm)
            say(ns, res[f'sample_actions_{ns}'])
        m.config.num_steps = 10
        if dev == 'cuda':
            torch.cuda.reset_peak_memory_stats()
            m.sample_actions(images, img_masks, lt, lm, state, noise=torch.randn(1, 50, 32, device=dev))
            torch.cuda.synchronize()
            res['peak_alloc_mib'] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            res['weights_mib'] = round(sum(p.numel() * p.element_size() for p in policy.parameters()) / 2**20, 1)
    out['results'] = res
    name = 'timing' + ('_cpu' if args.cpu else '') + ('_compile' if args.compile else '') + (f'_s{args.steps}' if args.compile and args.steps != '10' else '')
    (ROOT / f'tools/{name}.json').write_text(json.dumps(out, indent=1))
    say(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
