#!/usr/bin/env bash
# Run the upstream motorcycle example with memory settings for an 11 GB GPU.
# Pass additional OmegaConf overrides after the installation directory.
set -euo pipefail
workspace="$(cd "${1:?Specify the directory created by setup_zeronvs.sh}" && pwd)"
shift
cd "$workspace/ZeroNVS"
export PYTHONPATH="$workspace/compat:$PWD:$PWD/zeronvs_diffusion/zero123"
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export MAX_JOBS="${MAX_JOBS:-3}"

if [[ ! -s zeronvs-weights.ckpt ]]; then
    echo "Run prepare_zeronvs_checkpoint.py first. See the ZeroNVS instructions." >&2
    exit 1
fi

# Retain the original two resolutions and camera parameters. Use one random
# view at a time and fewer samples per ray to fit the smaller memory budget.
"$workspace/.venv/bin/python" launch.py --config configs/zero123_scene.yaml --train --gpu 0 \
    system.guidance.cond_image_path=motorcycle.png data.image_path=motorcycle.png \
    system.guidance.pretrained_model_name_or_path=zeronvs-weights.ckpt \
    system.guidance.pretrained_config=zeronvs_config.yaml \
    data.view_synthesis=null data.default_elevation_deg=31.0 data.default_fovy_deg=52.55 \
    'data.random_camera.fovy_range=[52.55,52.55]' data.random_camera.eval_fovy_deg=52.55 \
    system.loss.lambda_opaque=0.0 'system.background.color=[0.5,0.5,0.5]' \
    system.background.random_aug=true system.background.random_aug_prob=1.0 \
    system.guidance.guidance_scale=9.5 system.renderer.near_plane=0.5 \
    system.renderer.far_plane=1000.0 system.guidance.precomputed_scale=0.7 \
    system.guidance.use_anisotropic_schedule=true system.guidance.anisotropic_offset=1000 \
    'data.random_camera.batch_size=[1,1]' system.renderer.num_samples_per_ray=16 \
    system.renderer.num_samples_per_ray_importance=8 system.renderer.num_samples_per_ray_proposal=16 \
    "$@"
