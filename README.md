# Variational Bayesian Compression of Neural Networks for Identifying Causal Direction (COMIC)
This is the implementation of our paper:
Quang-Duy Tran, Bao Duong, Phuoc Nguyen, and Thin Nguyen. [Identifying Causal Direction via Variational Bayesian Compression](https://proceedings.mlr.press/v267/tran25a.html). In Proceedings of the 42nd International Conference on Machine Learning (ICML), 2025.

## Dependences 
The configuration for the conda environment is available at [```env.yml```](env.yml).

## Running Experiments
To run the experiments, use the [```exps/run.py```](exps/run.py) with the following configurations:
- ```--cfg [dataset]```: the benchmark dataset,
- ```--methods [method names]```: the methods to run, separated by spaces,
- ```--n_jobs [no. threads]```: number of CPU threads to run simultaneously.

For example, to run an experiment with COMIC on the Tübingen dataset using 25 CPU threads, run the following command:
```bash
python exps/run.py --cfg Tuebingen --methods COMIC --n_jobs 25
```

To run experiments on all benchmarks, use the [```run.sh```](run.sh) file.

To see all available configurations for each experiment, run the python file with ```-h``` or ```--help```.

## Acknowledgments

- The implementation of the [```compression.py```](src/methods/modules/COMIC/compression.py), [```bayesian_layers.py```](src/methods/modules/COMIC/bayesian_layers.py), and [```bayesian_net.py```](src/methods/modules/COMIC/bayesian_net.py) files are based on the [KarenUllrich/Tutorial_BayesianCompressionForDL](https://github.com/KarenUllrich/Tutorial_BayesianCompressionForDL) repository.
- The experiment helper functions in [```exps.py```](src/utils/exps.py) and [```misc.py```](src/utils/misc.py) are implemented by [Bao Duong](https://github.com/baosws).

## Citation
If you find our code helpful, please cite us as:
```
@inproceedings{tran2025identifying,
  author = {Tran, Quang-Duy and Duong, Bao and Nguyen, Phuoc and Nguyen, Thin},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  title = {Identifying Causal Direction via Variational {B}ayesian Compression},
  year = {2025},
  pages = {59945--59968},
  volume = {267},
  series = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
}
```
