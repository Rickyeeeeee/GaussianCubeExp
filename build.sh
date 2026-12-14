conda install -y \
  pytorch=1.13.1 torchvision=0.14.1 torchaudio=0.13.1 \
  pytorch-cuda=11.7 \
  -c pytorch -c nvidia

conda install -y -c conda-forge mpi4py

python -m pip install \
  "numpy<2" \
  tqdm imageio imageio-ffmpeg tensorboard six \
  trimesh omegaconf "plyfile==0.8.1" \
  kiui scipy opencv-python \
  "transformers==4.36.2" "huggingface_hub<0.26"

# export CUDA_HOME=/usr/local/cuda-11.7
# export PATH="$CUDA_HOME/bin:$PATH"
export CC=/usr/bin/gcc-11
export CXX=/usr/bin/g++-11

nvcc --version
gcc-11 --version

python -m pip install --no-build-isolation \
  "git+https://github.com/graphdeco-inria/diff-gaussian-rasterization.git"