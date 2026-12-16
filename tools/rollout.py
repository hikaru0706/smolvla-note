"""1 エピソードを最後まで動かし、手先の道すじ・グリッパの指令・成否を記録する（指示の文を差し替えられる）。

最初の場面の正面カメラの画像（512×512、モデルが見る向き）と、物の位置（画像の上の座標と名前）も書き出す。
  ~/personal/vla-bench/.venv/bin/python -I tools/rollout.py --suite libero_10 --task 0 --ep 0 \
      --texts "put both the alphabet soup and the tomato sauce in the basket|pick up the ketchup and place it in the basket"
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, load_policy, load_processors, say  # noqa: E402
from lab import get_camera_transform_matrix, r  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = ROOT / 'public/lab'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', default='libero_10')
    ap.add_argument('--task', type=int, default=0)
    ap.add_argument('--ep', type=int, default=0)
    ap.add_argument('--texts', default='', help='| で区切った指示（空なら元の指示だけ）')
    ap.add_argument('--name', default='roll')
    ap.add_argument('--snap', default='', help='正面カメラの画像も残す歩（, 区切り）')
    args = ap.parse_args()

    from lerobot.envs import make_env_pre_post_processors, prepare_canonical_observation
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_task_env
    from lerobot.processor import bind_relative_anchor, policy_output_to_transition, transition_to_policy_action
    from lerobot.utils.constants import ACTION
    from lerobot.utils.random_utils import set_seed
    from PIL import Image

    policy, cfg = load_policy('cuda')
    pre, post = load_processors(cfg, 'cuda')
    ecfg = LiberoEnvConfig(task=args.suite, task_ids=[args.task])
    env_pre, env_post = make_env_pre_post_processors(env_cfg=ecfg, policy_cfg=cfg)
    env = make_task_env(ecfg, task_group=args.suite, task_id=args.task, n_envs=1, use_async_envs=False)
    snaps = [int(s) for s in args.snap.split(',') if s]
    runs = []
    orig = None
    W = 512
    for ti, text in enumerate([None] + [t for t in args.texts.split('|') if t]):
        env._build()
        inner = env._envs[0]
        inner = getattr(inner, 'unwrapped', inner)
        inner.init_state_id = args.ep
        set_seed(1000 + args.ep)
        policy.reset(); pre.reset(); post.reset()
        bind_relative_anchor(policy, pre)
        obs, info = env.reset(seed=[1000 + args.ep])
        raw = inner._env
        sim = raw.env.sim
        if orig is None:
            orig = list(env.call('task_description'))[0]
            Tm = get_camera_transform_matrix(sim, 'agentview', W, W)

            def proj(P):
                P = np.asarray(P, dtype=np.float64)
                h = np.concatenate([P, np.ones(P.shape[:-1] + (1,))], -1) @ Tm.T
                u, v = h[..., 0] / h[..., 2], h[..., 1] / h[..., 2]
                return np.stack([W - 1 - u, v], -1)
            img = sim.render(camera_name='agentview', width=W, height=W)[::-1, ::-1]
            Image.fromarray(np.ascontiguousarray(img)).save(OUT / f'{args.name}_front.jpg', quality=88)
            objs = {}
            for name, ob in raw.env.objects_dict.items():
                bid = sim.model.body_name2id(ob.root_body)
                objs[name] = r(proj(sim.data.body_xpos[bid]), 1)
            say('objects', objs)
        if text is None:
            text = orig
        def obj_xyz():
            return {n: raw.env.sim.data.body_xpos[raw.env.sim.model.body_name2id(ob.root_body)].copy()
                    for n, ob in raw.env.objects_dict.items()}
        start_xyz = obj_xyz()
        eef, grip = [], []
        step, success = 0, False
        max_steps = env.call('_max_episode_steps')[0]
        while step < max_steps:
            o = prepare_canonical_observation(obs)
            o['task'] = [text]
            o = env_pre(o)
            o = pre(o)
            eef.append(raw.env.sim.data.site_xpos[raw.env.robots[0].eef_site_id].copy())
            if ti == 0 and step in snaps:
                im = raw.env.sim.render(camera_name='agentview', width=W, height=W)[::-1, ::-1]
                Image.fromarray(np.ascontiguousarray(im)).save(OUT / f'{args.name}_s{step}.jpg', quality=88)
            with torch.inference_mode():
                a = policy.select_action(o)
            a = transition_to_policy_action(policy_output_to_transition(a))
            a = post(a)
            a = env_post({ACTION: a})[ACTION]
            an = a.to('cpu').numpy()
            grip.append(float(an[0, -1]))
            obs, reward, term, trunc, info = env.step(an)
            step += 1
            if bool(np.asarray(term)[0]) or bool(np.asarray(trunc)[0]):
                success = bool(np.asarray(info.get('is_success', [False]))[0]) if isinstance(info, dict) else False
                break
        eef.append(raw.env.sim.data.site_xpos[raw.env.robots[0].eef_site_id].copy())
        end_xyz = obj_xyz()
        moved = {n: round(float(np.linalg.norm(end_xyz[n] - start_xyz[n])), 3) for n in end_xyz}
        bk = [n for n in end_xyz if n.startswith('basket')]
        inb = []
        if bk:
            b = end_xyz[bk[0]]
            inb = [n for n in end_xyz if n not in bk and np.linalg.norm(end_xyz[n][:2] - b[:2]) < 0.08]
        say(f'text={text!r} steps={step} success={success} in_basket={inb} moved={moved}')
        runs.append(dict(text=text, steps=step, success=success, path=r(proj(np.array(eef)), 1),
                         z=r(np.array(eef)[:, 2], 3), grip=r(grip, 2), moved=moved, in_basket=inb,
                         end=r(proj(np.array(list(end_xyz.values()))), 1), end_names=list(end_xyz)))
    out = dict(suite=args.suite, task=args.task, ep=args.ep, orig=orig, objects=objs, runs=runs)
    (OUT / f'{args.name}.json').write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')))
    say('wrote', OUT / f'{args.name}.json')
    env.close()


if __name__ == '__main__':
    main()
