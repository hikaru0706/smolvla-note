"""公開の SmolVLA（LIBERO 用）の部品ごとのパラメータ数・形・トークンの数を数えて tools/measure.json に書く（CPU で動く）。"""
import json
import sys

sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import ROOT, load_policy, say  # noqa: E402

import torch  # noqa: E402


def n(mod):
    return sum(p.numel() for p in mod.parameters()) if mod is not None else 0


def main():
    policy, cfg = load_policy('cpu')
    m = policy.model
    vwe = m.vlm_with_expert
    vlm = vwe.get_vlm_model()
    tc = vwe.config.text_config
    ex = vwe.lm_expert
    out = {}
    dtypes = {}
    for name, p in policy.named_parameters():
        dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
    out['dtypes'] = dtypes
    total = n(policy)
    sa_idx = [i for i in range(len(ex.layers)) if i % cfg.self_attn_every_n_layers == 0]
    ca_idx = [i for i in range(len(ex.layers)) if i % cfg.self_attn_every_n_layers != 0]
    parts = {
        'vision_encoder': n(vlm.vision_model),
        'connector': n(vlm.connector),
        'embed_tokens': n(vlm.text_model.embed_tokens),
        'text_layers': n(vlm.text_model.layers),
        'text_norm': n(vlm.text_model.norm),
        'lm_head': n(vwe.vlm.lm_head),
        'expert_sa_layers': sum(n(ex.layers[i]) for i in sa_idx),
        'expert_ca_layers': sum(n(ex.layers[i]) for i in ca_idx),
        'expert_norm': n(ex.norm),
        'state_proj': n(m.state_proj),
        'action_in_proj': n(m.action_in_proj),
        'action_out_proj': n(m.action_out_proj),
        'action_time_mlp': n(m.action_time_mlp_in) + n(m.action_time_mlp_out),
    }
    other = total - sum(parts.values())
    parts['other'] = other
    out['params'] = parts
    out['total'] = total
    out['expert_total'] = (parts['expert_sa_layers'] + parts['expert_ca_layers'] + parts['expert_norm']
                           + parts['action_in_proj'] + parts['action_out_proj'] + parts['action_time_mlp'])
    out['text_layer_one'] = n(vlm.text_model.layers[0])
    out['expert_sa_one'] = n(ex.layers[sa_idx[0]])
    out['expert_ca_one'] = n(ex.layers[ca_idx[0]])
    l0, l1 = ex.layers[sa_idx[0]].self_attn, ex.layers[ca_idx[0]].self_attn
    out['expert_shapes'] = {
        'sa': {k: list(getattr(l0, k).weight.shape) for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj')},
        'ca': {k: list(getattr(l1, k).weight.shape) for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj')},
        'mlp': {k: list(getattr(ex.layers[0].mlp, k).weight.shape) for k in ('gate_proj', 'up_proj', 'down_proj')},
    }
    out['vlm_text'] = dict(hidden=tc.hidden_size, inter=tc.intermediate_size, heads=tc.num_attention_heads,
                           kv=tc.num_key_value_heads, head_dim=tc.head_dim, vocab=tc.vocab_size,
                           layers_kept=len(vlm.text_model.layers), layers_orig=32, rope=str(getattr(tc, 'rope_parameters', None)))
    ec = ex.config
    out['expert'] = dict(hidden=ec.hidden_size, inter=ec.intermediate_size, heads=ec.num_attention_heads,
                         kv=ec.num_key_value_heads, head_dim=ec.head_dim, layers=len(ex.layers),
                         sa_layers=sa_idx, ca_layers=ca_idx)
    vc = vwe.config.vision_config
    out['vision'] = dict(hidden=vc.hidden_size, layers=vc.num_hidden_layers, heads=vc.num_attention_heads,
                         image=vc.image_size, patch=vc.patch_size, inter=vc.intermediate_size,
                         scale_factor=vwe.config.scale_factor)
    out['connector_shapes'] = {k: list(p.shape) for k, p in vlm.connector.named_parameters()}

    # 形を実際に流して確かめる（ゼロの画像・ダミーの文）
    with torch.no_grad():
        img = torch.zeros(1, 3, 512, 512)
        vis = vlm.vision_model(pixel_values=img.to(vlm.vision_model.dtype)).last_hidden_state
        con = vlm.connector(vis)
    out['flow_shapes'] = {'vision_out': list(vis.shape), 'connector_out': list(con.shape)}
    out['config'] = {k: getattr(cfg, k) for k in (
        'chunk_size', 'n_action_steps', 'num_steps', 'max_state_dim', 'max_action_dim', 'tokenizer_max_length',
        'num_vlm_layers', 'self_attn_every_n_layers', 'expert_width_multiplier', 'min_period', 'max_period',
        'attention_mode', 'train_expert_only', 'freeze_vision_encoder', 'pad_language_to')}
    out['config']['resize_imgs_with_padding'] = list(cfg.resize_imgs_with_padding)
    out['config']['input_features'] = {k: list(v.shape) for k, v in cfg.input_features.items()}
    out['config']['output_features'] = {k: list(v.shape) for k, v in cfg.output_features.items()}
    (ROOT / 'tools/measure.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    say(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
