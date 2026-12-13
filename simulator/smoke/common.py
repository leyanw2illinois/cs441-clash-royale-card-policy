import os
SIM = os.path.expanduser('~/katacr-reproduction/sim')
os.environ.setdefault('JAVA_HOME', SIM + '/jdk21')
INSTALL = SIM + '/crforge/env/build/install/env'
TABLES = SIM + '/crforge-cache/tables/16.635.8'
HOG26 = ['HogRider', 'Musketeer', 'Cannon', 'IceGolemite', 'IceSpirits', 'Skeletons', 'Fireball', 'Log']
BEATDOWN = ['Giant', 'Balloon', 'DarkWitch', 'DarkPrince', 'Firecracker', 'ElectroWizard', 'Bats', 'Arrows']
