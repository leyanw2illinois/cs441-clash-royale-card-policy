set -x
cd ~/katacr-detector
/opt/conda/bin/mamba create -y -p envs/det python=3.11 pip > logs/env_create.log 2>&1
envs/det/bin/pip install --no-cache-dir torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121 > logs/env_torch.log 2>&1
envs/det/bin/pip install --no-cache-dir ultralytics==8.1.24 numpy==1.26.4 opencv-python-headless==4.9.0.80 pillow==10.3.0 scipy==1.13.1 pandas==2.2.2 tqdm matplotlib==3.8.2 lap > logs/env_ultra.log 2>&1
envs/det/bin/python -c "import torch,ultralytics;print(torch.__version__,torch.cuda.is_available(),ultralytics.__version__)" > logs/env_check.log 2>&1
echo ENV_DONE >> logs/env_check.log
