set -ex
cd ~/katacr-reproduction
envs/policy/bin/python -m venv envs/det
P=envs/det/bin/pip
$P install -q --upgrade pip
$P install -q torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
$P install -q numpy==1.26.4 opencv-python-headless==4.9.0.80 matplotlib==3.8.2 pandas==2.2.2 seaborn==0.13.2 scipy==1.13.1 pillow==10.3.0 PyYAML==6.0.3 requests tqdm==4.66.2 psutil py-cpuinfo==9.0.0 thop==0.1.1.post2209072238 lapx==0.10.0 jax==0.4.26 jaxlib==0.4.26
$P install -q --no-deps ultralytics==8.1.24
envs/det/bin/python -c "import torch,ultralytics,cv2,jax;print('OK',torch.__version__,torch.cuda.is_available(),ultralytics.__version__,cv2.__version__)"
