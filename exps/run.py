import logging
import sys
import warnings
with warnings.catch_warnings():
    warnings.simplefilter('ignore', category=DeprecationWarning)
    import pandas as pd

from argparse import ArgumentParser
from datetime import datetime
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from pprint import PrettyPrinter

sys.path.append('')
warnings.simplefilter('ignore', category=Warning)

from src.globals import *
from src.utils.exps import generate_datasets, prepare_experiment
from src.utils.metrics import compute_acc, compute_audrc, compute_auroc, compute_bidirectional_auroc_wrapper
from src.utils.misc import Timer


pprinter = PrettyPrinter(indent=2, sort_dicts=False)


def process(method: Method, save_dir: Path, verbose: bool, dataset: Datapoint):
    instance_name = dataset.params['dataset'] + ', ' + ', '.join([f'{k}: {v}' for k, v in dataset.params['kwargs'].items()])
    samples: Datasamples = dataset.samples
    info: Datainfo = dataset.samples.info
    result_dict = {
        "dataset": dataset.params['dataset'],
        "model": info.model,
        "pair_id": info.pair_id,
    }
    tmp_path = save_dir / 'tmp.txt'
    if verbose:
        print(' \u27f3 Starting', instance_name)
    pair_save_dir = save_dir / 'tmps' / f'{instance_name.replace(" ", "").replace(",", "_").replace(":", "_")}'
    scores: dict = method.func(samples, save_dir=pair_save_dir)
    if verbose:
        print(' \u2714 Finished', instance_name + ', score:', scores['score'])
    with open(tmp_path, 'a') as f:
        f.write(instance_name + '\n')
        PrettyPrinter(indent=2, sort_dicts=False, stream=f).pprint(scores)

    result_dict.update(scores)
    result_dict.update({'weight': info.weight})

    return result_dict


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--cfg', '-c', type=str, default='sanity')
    parser.add_argument('--methods', '-m', nargs='+', type=str, default=['COMIC'])
    parser.add_argument('--log', '-l', type=str, default='INFO', choices='FATAL ERROR WARN INFO DEBUG NOTSET'.split())
    parser.add_argument('--n_jobs', '-j', type=int, default=1)
    parser.add_argument('--override', '-o', action='store_true')
    parser.add_argument('--run_name', '-n', type=str, default=f'exp_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
    parser.add_argument('--exp_type', '-t', type=str, default='run')
    parser.add_argument('--verbose', '-v', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=eval(f'logging.{args.log}'))

    methods, cfg = prepare_experiment(args=args)
    exp_name = '{cfg}_{exp_name}'.format(cfg=args.cfg, exp_name=cfg.get('exp_name', 'test'))
    print('Experiment:', exp_name)
    print('Result dir:', args.run_name)
    with Timer(name='data loading', verbose=True):
        datasets = generate_datasets(cfg['data'])
    results = []
    for method in methods:
        # Preparation
        save_dir: Path = Path(SAVE_DIR.format(run_name=args.run_name, exp_name=f'{exp_name}_{method.name}')) / method.hash
        print(f'{method.hash=}')
        save_path = save_dir / 'cache.csv'
        save_dir.mkdir(parents=True, exist_ok=True)

        tmp_path = save_dir / 'tmp.txt'
        pprinter.pprint(method.params)
        with open(tmp_path, 'w' if args.override else 'a') as f:
            f.write(method.name + '\n')
            PrettyPrinter(indent=2, sort_dicts=False, stream=f).pprint(method.params)

        process_method = partial(process, method, save_dir, args.verbose)
        n_jobs = min(args.n_jobs, len(datasets))

        # Run exps
        with Timer(name=f'method: {method.name}', verbose=True):
            if n_jobs > 1:
                with Pool(args.n_jobs) as p:
                    results = list(p.map(process_method, datasets))
            else:
                results = list(map(process_method, datasets))
        results_df = pd.DataFrame(results)

        # Save results
        print('Result file:', save_path)
        if not save_path.exists() or args.override:
            results_df.to_csv(save_path)
        else:
            cache_results_df = pd.read_csv(save_path, index_col=0, header=0)
            cache_results_df = pd.concat([cache_results_df, results_df])
            cache_results_df.to_csv(save_path)

        # Compute summary
        predictions = results_df['score'].to_numpy()
        weights = results_df['weight'].to_numpy()
        res_method_name = results_df['method'][0]
        pair_ids = results_df['pair_id'].to_list()
        dataset = results_df['model'][0] if len(results_df['model'][0]) > 0 else results_df['dataset'][0]
        
        acc = compute_acc(predictions=predictions, weights=weights)
        audrc = compute_audrc(predictions=predictions, weights=weights)
        auroc = compute_auroc(predictions=predictions, weights=weights)
        try:
            biauroc = compute_bidirectional_auroc_wrapper(
                dataset=dataset, pair_ids=pair_ids, predictions=predictions, weights=weights)
        except:
            biauroc = float('nan')

        # Save summary
        summary_df: pd.DataFrame = pd.DataFrame.from_dict([{
            'Method': res_method_name,
            'Accuracy': acc,
            'AUDRC': audrc,
            'AUROC': auroc,
            'Bi-AUROC': biauroc,
        }], orient='columns')
        summary_path = save_dir / 'summary.csv'
        print(summary_df)
        with open(tmp_path, 'a') as f:
            f.write('\n')
            PrettyPrinter(stream=f).pprint(summary_df)
            f.write('-' * 80)
            f.write('\n')
        if not summary_path.exists() or args.override:
            summary_df.to_csv(summary_path)
        else:
            cache_summary_df = pd.read_csv(summary_path, header=0)
            cache_summary_df = pd.concat([cache_summary_df, summary_df])
            cache_summary_df.to_csv(summary_path)

        # Save params
        params_str = f'{res_method_name}:\n' \
            + '\n'.join([f'  {k}: {v}' for k, v in method.params.items()]) + '\n'
        params_path = save_dir / 'params.yml'
        if not params_path.exists() or args.override:
            with open(params_path, 'w') as f:
                f.write(params_str)
        else:
            with open(params_path, 'a') as f:
                f.write(params_str)