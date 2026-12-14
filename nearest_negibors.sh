CUDA_VISIBLE_DEVICES=7 python scripts/clip_nearest_neighbors.py \
  --input-dir output/gaussiancube_chair_100_seed0 \
  --output-dir output/gaussiancube_chair_100_seed0/clip_nn \
  --view-step 5 --batch-size 16 --device cuda \
  --top-k 5 --top-pairs 20