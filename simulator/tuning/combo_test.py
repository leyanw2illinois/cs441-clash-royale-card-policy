import site, sys, os
site.addsitedir(os.path.expanduser('~/katacr-reproduction/sim/venv/lib/python3.11/site-packages'))
os.environ.setdefault('JAVA_HOME', os.path.expanduser('~/katacr-reproduction/sim/jdk21'))
import numpy, torch, jpype, crforge_env
print('numpy', numpy.__version__, numpy.__file__)
print('torch', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
print('jpype', jpype.__version__, 'crforge_env', crforge_env.__file__)
from crforge_env import VectorBattle
SIM = os.path.expanduser('~/katacr-reproduction/sim')
v = VectorBattle(2, 2, install=SIM + '/crforge/env/build/install/env', tables=SIM + '/crforge-cache/tables/16.635.8')
v.reset([1, 2], ['Giant','Knight','Archer','Musketeer','Skeletons','IceSpirits','Fireball','Log'], ['Giant','Knight','Archer','Musketeer','Skeletons','IceSpirits','Fireball','Log'])
for _ in range(50): v.step()
print('obs', v.observations.shape, v.observations.dtype, int(v.observations[0,0].sum()) != 0, torch.as_tensor(v.observations[:, 0, :4]).cuda().sum().item() if torch.cuda.is_available() else 'cpu')
v.close()
