MASTER_ADDR=127.0.0.1 CUDA_VISIBLE_DEVICES=2 python inference.py \
  --model_name shapenet_chair \
  --exp_name ./output/gaussiancube_chair_5000_seed0 \
  --config configs/shapenet_uncond.yml \
  --rescale_timesteps 300 \
  --num_samples 100 \
  --seed 0