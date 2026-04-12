from collections import namedtuple
from pathlib import Path

PROJECT_ROOT = Path(__file__).absolute().parent.parent

GEN_FILE  = 'src/utils/data.py'
SAVE_DIR  = 'exps/results/results_{run_name}/{exp_name}'
CONF_FILE = 'exps/configs/{exp_type}/{cfg_name}.yml'

LEVEL_SEP   = '__'

Method = namedtuple('Method', ['name', 'func', 'params', 'hash'])
Datapoint = namedtuple('Datapoint', ['samples', 'params'])
Datasamples = namedtuple('Datasamples', ['cause', 'effect', 'info'])
Datainfo = namedtuple('Datainfo', ['model', 'pair_id', 'weight', 'discrete', 'multivariate'], defaults=[None, None, 1.0, False, False])