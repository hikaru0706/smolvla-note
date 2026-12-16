"""1 回の推論（10 歩）で GPU が実際に計算している時間と、起動したカーネルの数を数える（torch.profiler）。

  ~/personal/vla-bench/.venv/bin/python -I tools/profile_step.py   → tools/profile.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, load_policy, say  # noqa: E402
from timing import batch  # noqa: E402

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402


def main():
    policy, cfg = load_policy('cuda')
    m = policy.model
    b = batch('cuda')
    out = {}
    with torch.inference_mode():
        images, img_masks = policy.prepare_images(b)
        state = policy.prepare_state(b)
        lt, lm = b['observation.language.tokens'], b['observation.language.attention_mask']
        noise = torch.randn(1, 50, 32, device='cuda')
        for ns in (1, 10):
            m.config.num_steps = ns
            for _ in range(10):
                m.sample_actions(images, img_masks, lt, lm, state, noise=noise)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                t = time.perf_counter()
                for _ in range(5):
                    m.sample_actions(images, img_masks, lt, lm, state, noise=noise)
                torch.cuda.synchronize()
                wall = (time.perf_counter() - t) / 5 * 1e3
            ev = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            busy = sum(e.device_time for e in ev) / 5 / 1e3  # ms
            out[f'steps_{ns}'] = dict(wall_ms=round(wall, 2), gpu_kernel_ms=round(busy, 2), kernels=len(ev) // 5)
            say(ns, out[f'steps_{ns}'])
    (ROOT / 'tools/profile.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
