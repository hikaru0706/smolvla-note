"""道具の共通部分：vla-bench の環境（HF のキャッシュ・LIBERO の設定）を借りて、公開の SmolVLA（LIBERO 用）を読む。

実行は vla-bench の venv の python を -I で（lerobot 0.7.1・transformers 5.22・torch 2.15）。
  ~/personal/vla-bench/.venv/bin/python -I tools/measure.py
ネットには出ない（HF_HUB_OFFLINE=1）。重みは vla-bench のキャッシュにあるものだけを読む。
"""
import os
import pathlib
import sys

VB = pathlib.Path.home() / 'personal/vla-bench'
ROOT = pathlib.Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HUB_CACHE', str(VB / '.hf-cache'))
os.environ.setdefault('HF_XET_CACHE', str(VB / '.hf-cache/xet'))
os.environ.setdefault('LIBERO_CONFIG_PATH', str(VB / '.libero'))
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
for k in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE', 'HF_HUB_DISABLE_TELEMETRY'):
    os.environ[k] = '1'
# 生成物（torch.compile のキャッシュ）は vla-bench に混ぜない
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', str(ROOT / 'tools/.cache/inductor'))
os.environ.setdefault('TRITON_CACHE_DIR', str(ROOT / 'tools/.cache/triton'))

MODEL = 'lerobot/smolvla_libero'
RENAME = {'observation.images.image': 'observation.images.camera1',
          'observation.images.image2': 'observation.images.camera2'}


def load_policy(device='cpu', **overrides):
    """公開の smolvla_libero を読む。overrides は設定の上書き（例 num_steps=1）"""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    cfg = PreTrainedConfig.from_pretrained(MODEL)
    cfg.device = device
    for k, v in overrides.items():
        setattr(cfg, k, v)
    policy = SmolVLAPolicy.from_pretrained(MODEL, config=cfg)
    policy.to(device)
    policy.eval()
    return policy, cfg


def load_processors(cfg, device='cpu'):
    from lerobot.policies import make_pre_post_processors
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=MODEL,
        preprocessor_overrides={'device_processor': {'device': device},
                                'rename_observations_processor': {'rename_map': RENAME}})
    return pre, post


def say(*a):
    print(*a, flush=True, file=sys.stderr)
