"""実験のページのデータを作る：LIBERO の場面で、公開の SmolVLA の「雑音 → 行動の塊」の 10 歩を取り出す。

場面ごとに書き出すもの（public/lab/）
- 表示用の画像（正面カメラ 512×512 と手首カメラ 256×256、モデルが見る向き＝180° 回したもの）
- 種（初めの雑音）K 個それぞれの、オイラー法の各歩の x_τ と、そこから見積もった「きれいな行動」 x̂₀ = x_τ − τ v
- それぞれの行動の塊を、シミュレータで本当に 50 歩動かした手先の道すじ（画像の上の座標）
- 歩数（num_steps）を変えたときの結果と、種どうしのばらつき
- 行動のトークンが VLM のどのトークンを見ているか（層ごと、頭と 50 個の行動で平均）
- 検算：手で回したオイラー法の結果と、lerobot の sample_actions の結果の差

実行（GPU が空いているとき、vla-bench の venv で）:
  ~/personal/vla-bench/.venv/bin/python -I tools/lab.py --suite libero_10 --task 0 --ep 0 --frames 0,60
  --explore を付けると、書き出さずに場面ごとのばらつきだけを表示する
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, load_policy, load_processors, say  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = ROOT / 'public/lab'


def r(x, d=4):
    """JSON を小さくするための丸め"""
    return np.round(np.asarray(x, dtype=np.float64), d).tolist()


def get_camera_transform_matrix(sim, name, H, W):
    """robosuite.utils.camera_utils と同じ式（h5py を入れずに済ませるため写した）：世界の座標 → 画素"""
    cid = sim.model.camera_name2id(name)
    fovy = sim.model.cam_fovy[cid]
    f = 0.5 * H / np.tan(fovy * np.pi / 360)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    R = np.eye(4)
    R[:3, :3] = sim.data.cam_xmat[cid].reshape(3, 3)
    R[:3, 3] = sim.data.cam_xpos[cid]
    R = R @ np.diag([1, -1, -1, 1])  # MuJoCo のカメラの軸 → 画像の軸
    Ke = np.eye(4)
    Ke[:3, :3] = K
    return Ke @ np.linalg.inv(R)


class AttnTap:
    """SmolVLMWithExpertModel.eager_attention_forward を包んで、確率（頭で平均）を受け取る"""

    def __init__(self, vwe):
        self.vwe = vwe
        self.orig = vwe.eager_attention_forward
        self.on = False
        self.calls = []
        vwe.eager_attention_forward = self.fwd

    def fwd(self, attention_mask, batch_size, head_dim, q, k, v):
        out = self.orig(attention_mask, batch_size, head_dim, q, k, v)
        if self.on:
            vwe = self.vwe
            g = vwe.num_attention_heads // vwe.num_key_value_heads
            kk = k.repeat_interleave(g, dim=2).float().transpose(1, 2)  # B,H,L,D
            qq = q.float().transpose(1, 2)
            w = (qq @ kk.transpose(2, 3)) * head_dim ** -0.5
            w = torch.where(attention_mask[:, None], w, torch.finfo(w.dtype).min)
            p = torch.softmax(w, dim=-1).mean(1)  # B,Lq,Lk（頭で平均）
            self.calls.append(p.detach().cpu())
        return out


def trace_sample(model, images, img_masks, lang_tokens, lang_masks, state, noise, num_steps, tap=None):
    """lerobot の sample_actions と同じ計算を、歩ごとに x_t と v_t を残しながら回す（RTC なし）"""
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, state=state)
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
    _, past = model.vlm_with_expert.forward(attention_mask=prefix_att_2d, position_ids=pos, past_key_values=None,
                                            inputs_embeds=[prefix_embs, None], use_cache=True)
    dt = -1.0 / num_steps
    x = noise
    xs, vs, attn = [x.clone()], [], []
    for step in range(num_steps):
        t = torch.full((x.shape[0],), 1.0 + step * dt, dtype=torch.float32, device=x.device)
        if tap is not None:
            tap.calls = []
            tap.on = True
        v = model.denoise_step(x_t=x, prefix_pad_masks=prefix_pad_masks, past_key_values=past, timestep=t)
        if tap is not None:
            tap.on = False
            attn.append(tap.calls)
        x = x + dt * v
        xs.append(x.clone())
        vs.append(v.clone())
    return torch.stack(xs, 1), torch.stack(vs, 1), attn, prefix_pad_masks, prefix_att_2d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', default='libero_10')
    ap.add_argument('--task', type=int, default=0)
    ap.add_argument('--ep', type=int, default=0)
    ap.add_argument('--frames', default='0', help='書き出す場面（エピソードの歩）')
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--explore', action='store_true')
    ap.add_argument('--name', default='scene')
    args = ap.parse_args()
    frames = [int(s) for s in args.frames.split(',')]

    from lerobot.envs import make_env_pre_post_processors, prepare_canonical_observation
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_task_env
    from lerobot.processor import bind_relative_anchor, policy_output_to_transition, transition_to_policy_action
    from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from lerobot.utils.random_utils import set_seed

    dev = 'cuda'
    policy, cfg = load_policy(dev)
    pre, post = load_processors(cfg, dev)
    model = policy.model
    tap = AttnTap(model.vlm_with_expert)
    ecfg = LiberoEnvConfig(task=args.suite, task_ids=[args.task])
    env_pre, env_post = make_env_pre_post_processors(env_cfg=ecfg, policy_cfg=cfg)
    env = make_task_env(ecfg, task_group=args.suite, task_id=args.task, n_envs=1, use_async_envs=False)
    env._build()
    inner = env._envs[0]
    inner = getattr(inner, 'unwrapped', inner)
    inner.init_state_id = args.ep
    set_seed(1000 + args.ep)
    policy.reset(); pre.reset(); post.reset()
    bind_relative_anchor(policy, pre)
    obs, info = env.reset(seed=[1000 + args.ep])
    task_text = list(env.call('task_description'))[0]
    say('task:', task_text)
    raw = inner._env

    def to_env(a_norm):
        """正規化された行動 (1,7) → 環境に渡す行動 (7,)"""
        a = transition_to_policy_action(policy_output_to_transition(a_norm))
        a = post(a)
        a = env_post({ACTION: a})[ACTION]
        return a.to('cpu').numpy()[0]

    def run_chunk(acts):
        """保存した状態から行動を順に実行して手先の位置を返し、状態を元に戻す"""
        s0 = raw.get_sim_state()
        ts0, done0 = raw.env.timestep, raw.env.done  # robosuite の歩数の上限に当たらないよう、歩数も戻す
        pts = [raw.env.sim.data.site_xpos[raw.env.robots[0].eef_site_id].copy()]
        grip = []
        for a in acts:
            o, _, _, _ = raw.step(a)
            pts.append(o['robot0_eef_pos'].copy())
            grip.append(float(a[-1]))
        raw.set_init_state(s0)
        raw.env.timestep, raw.env.done = ts0, done0
        return np.array(pts), grip

    scenes = []
    step = 0
    max_f = max(frames)
    while step <= max_f:
        o = prepare_canonical_observation(obs)
        o['task'] = [task_text]
        o = env_pre(o)
        o = pre(o)
        if step in frames:
            t0 = time.time()
            with torch.inference_mode():
                images, img_masks = policy.prepare_images(o)
                state = policy.prepare_state(o)
                lt, lm = o[OBS_LANGUAGE_TOKENS], o[OBS_LANGUAGE_ATTENTION_MASK]
                K = args.seeds
                rep = lambda t: t.repeat(K, *([1] * (t.dim() - 1)))  # noqa: E731
                I = [rep(i) for i in images]
                M = [rep(m) for m in img_masks]
                S, LT, LM = rep(state), rep(lt), rep(lm)
                noise = torch.stack([torch.randn(50, 32, generator=torch.Generator().manual_seed(s)) for s in range(K)]).to(dev)
                xs, vs, attn, ppm, pmask = trace_sample(model, I, M, LT, LM, S, noise, 10, tap)
                ref = model.sample_actions(I, M, LT, LM, S, noise=noise.clone())
                check = float((ref - xs[:, -1]).abs().max())
                by_steps = {}
                for ns in (1, 2, 3, 5, 10, 20, 50):
                    xs_n, _, _, _, _ = trace_sample(model, I, M, LT, LM, S, noise, ns)
                    by_steps[ns] = xs_n[:, -1, :, :7].float().cpu()
            xs7 = xs[..., :7].float().cpu()
            vs7 = vs[..., :7].float().cpu()
            taus = torch.tensor([1.0 - k / 10 for k in range(10)])
            x0hat = xs7[:, :10] - taus[None, :, None, None] * vs7  # 各歩の見積もり
            fin = xs7[:, -1]
            # ばらつき：種どうしの標準偏差（正規化の単位、50 歩×7 次元で平均）
            spread = {ns: float(v.std(0).mean()) for ns, v in by_steps.items()}
            dist50 = {ns: float((v - by_steps[50]).pow(2).mean().sqrt()) for ns, v in by_steps.items()}
            say(f'step {step}: check |manual - sample_actions| = {check:.3g}  spread {spread}  '
                f'({time.time() - t0:.1f}s)')
            first10 = fin[:, :10].mean(1)  # 最初の 10 歩の平均（正規化の単位）
            say('  first-10 mean per seed (x,y,z,grip):', np.round(first10[:, [0, 1, 2, 6]].numpy(), 2).tolist())
            if not args.explore:
                # 実行して手先の道すじ
                def env_acts(chunk):
                    return [to_env(chunk[None, j].to(dev)) for j in range(chunk.shape[0])]
                paths, paths1, paths_k, grips = [], [], [], []
                for s in range(K):
                    p, g = run_chunk(env_acts(fin[s]))
                    paths.append(p); grips.append(g)
                    p1, _ = run_chunk(env_acts(by_steps[1][s]))
                    paths1.append(p1)
                    pk = []
                    for k in range(10):
                        pkk, _ = run_chunk(env_acts(x0hat[s, k]))
                        pk.append(pkk)
                    paths_k.append(pk)
                W = 512
                sim = raw.env.sim
                img_disp = sim.render(camera_name='agentview', width=W, height=W)
                img_disp = img_disp[::-1, ::-1]  # robosuite の生の画像は上下逆。モデルは 180° 回したものを見る
                # 表示の向きに合わせた射影：生の画像の（行, 列）→ 180° 回す
                Tm = get_camera_transform_matrix(sim, 'agentview', W, W)

                def proj(P):
                    P = np.asarray(P)
                    h = np.concatenate([P, np.ones(P.shape[:-1] + (1,))], -1) @ Tm.T
                    u, v = h[..., 0] / h[..., 2], h[..., 1] / h[..., 2]  # u = 列、v = 行（生の画像、上下逆の座標）
                    return np.stack([W - 1 - u, v], -1)  # 180° 回す（列を左右反転、行は上下逆の座標→そのまま）
                from PIL import Image
                tag = f'{args.name}{step}'
                Image.fromarray(np.ascontiguousarray(img_disp)).save(OUT / f'{tag}_front.jpg', quality=88)
                wrist = (o['observation.images.camera2'][0].float().cpu().numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
                Image.fromarray(wrist).save(OUT / f'{tag}_wrist.jpg', quality=88)
                front_in = (o['observation.images.camera1'][0].float().cpu().numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
                Image.fromarray(front_in).save(ROOT / f'tools/out_{tag}_front_in.png')
                # 行動のトークンが見ている先：層ごと（最初の歩と最後の歩）、種と頭と 50 個の行動で平均
                n_pref = int(ppm.shape[1])
                valid = ppm[0].cpu().numpy().astype(bool)
                att = {}
                for k in (0, 9):
                    att[k] = [r(c.mean(0).mean(0).numpy(), 5) for c in attn[k]]  # 層ごとに [キーの数]
                # x̂₀ を正規化の単位で（7 次元）
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained('HuggingFaceTB/SmolVLM2-500M-Video-Instruct')
                ids = o[OBS_LANGUAGE_TOKENS][0].tolist()
                nl = int(o[OBS_LANGUAGE_ATTENTION_MASK][0].sum())
                words = [tok.decode([i]) for i in ids[:nl]]
                sc = dict(
                    step=step, tag=tag, check=check, n_prefix=n_pref, prefix_valid=valid.astype(int).tolist(),
                    lang_valid=nl, words=words, text=task_text,
                    x=r(xs7.numpy(), 2), x0hat=r(x0hat.numpy(), 2),
                    fin_env=[r(np.array(env_acts(fin[s])), 3) for s in range(K)],
                    by_steps0={str(ns): r(v[0].numpy(), 3) for ns, v in by_steps.items()},
                    spread={str(k): round(v, 4) for k, v in spread.items()},
                    dist50={str(k): round(v, 4) for k, v in dist50.items()},
                    eef0=r(proj(paths[0][0]), 1),
                    paths=[r(proj(p), 1) for p in paths], paths1=[r(proj(p), 1) for p in paths1],
                    paths_k=[[r(proj(p), 1) for p in pk] for pk in paths_k],
                    grips=[r(g, 2) for g in grips], attn=att,
                )
                (OUT / f'{tag}.json').write_text(json.dumps(sc, ensure_ascii=False, separators=(',', ':')))
                say('wrote', tag, os.path.getsize(OUT / f'{tag}.json'))
                scenes.append(dict(step=step, tag=tag, check=check, spread=sc['spread'], dist50=sc['dist50']))
        # 本体のエピソードを進める（lerobot-eval と同じ：10 歩ずつ実行）
        with torch.inference_mode():
            a = policy.select_action(o)
        a = transition_to_policy_action(policy_output_to_transition(a))
        a = post(a)
        a = env_post({ACTION: a})[ACTION]
        obs, reward, term, trunc, info = env.step(a.to('cpu').numpy())
        step += 1
        if bool(np.asarray(term)[0]) or bool(np.asarray(trunc)[0]):
            break
    if args.explore:
        return
    # 正規化の統計（ページで正規化の単位と実際の単位を行き来するため）
    from safetensors.torch import load_file
    import glob
    f = glob.glob(os.path.expanduser('~/personal/vla-bench/.hf-cache/models--lerobot--smolvla_libero/snapshots/*/policy_postprocessor_step_0_unnormalizer_processor.safetensors'))[0]
    st = load_file(f)
    stats = {k: r(v.float().numpy(), 5) for k, v in st.items() if k.startswith('action.')}
    out = dict(suite=args.suite, task=args.task, ep=args.ep, text=task_text, seeds=args.seeds, stats=stats,
               scenes=scenes, model='lerobot/smolvla_libero', note='GPU bf16（重みのまま）、lerobot 0.7.1')
    (OUT / f'{args.name}.json').write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')))
    say('wrote', OUT / f'{args.name}.json', os.path.getsize(OUT / f'{args.name}.json'))
    env.close()


if __name__ == '__main__':
    main()
