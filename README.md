# HW5: single-snapshot DOA estimation with a DNN (Bialer et al., ICASSP 2019)

```
HW5/
├── HW5.ipynb                report (loads checkpoints, makes all figures)
├── requirements.txt         packages to install
├── data_generation.py       course example (only used by the tests)
├── data/dataloader.py       signal model, on-the-fly training data, test sets
├── models/network.py        8-layer MLP: source-count head + one DOA head per K
├── training/losses.py       angle loss with 'sorted' (ours) or 'nearest' (paper) matching
├── training/trainer.py      training loop + validation every 500 iterations
├── training/utils.py        device, seeds, parameter count, checkpoints
├── evaluation/metrics.py    predictions, RMSE (both metrics), counting accuracy
├── evaluation/baselines.py  ML (K=1,2), alternating projections, SS-MUSIC, SS-MDL/AIC, CRB
├── experiments/run_experiment.py   configurations + command-line training
├── tests/test_basic.py      sanity checks
└── checkpoints/             trained models (torch.save)
```

Setup (once). The environment lives outside the project folder so it never ends up in the submission:

```
python3 -m venv ~/venvs/hw5
source ~/venvs/hw5/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name hw5 --display-name "Python (hw5)"
```

Then select the "Python (hw5)" kernel in the notebook. Run everything below from the `HW5/` folder with the environment activated:

```
python -m tests.test_basic                                # sanity checks
python -m experiments.run_experiment --config final       # saves checkpoints/final.pt
python -m experiments.run_experiment --config core        # final + 3 ablations (4 runs)
python -m experiments.run_experiment --config fov20      # network for the 20 deg window (Fig. 2 check)
python -m experiments.run_experiment --config thin short paper   # optional extras
```

`--iters` and `--batch` override the number of iterations and the batch size.
