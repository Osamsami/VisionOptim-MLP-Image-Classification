# VisionOptim | Comparing SGD and Adam

The old [notebook](VisionOptim/notebook/VisionOptim.ipynb) called a plain gradient step “Adam” and inspected test data each epoch. Its optimizer ranking is withdrawn. The old figures under VisionOptim/visuals are historical. The reusable [MLP](src/mlp.py) already contained Adam. Both methods now share its gradients.

## Reproduce the measured comparison

From this repository root in a Python 3.11 environment:

~~~sh
python -m pip install -r requirements.txt
python -m unittest test_compare
python compare.py --out runs/reproduction
~~~

[Corrected notebook](VisionOptim/notebook/MatchedOptimizers.ipynb) (Jupyter optional) · [Measured results and environment](results/digits.json)

The offline benchmark uses scikit-learn's 8×8 digits, scaled by 16. Stratified splits use seeds 19 and 23. There are 1,077 training, 360 validation and 360 test examples. For each seed (7, 42, 123), both optimizers start from identical weights, use the same mini-batch permutations, 64 ReLU hidden units, batch size 64 and 20 epochs. Each method gets three learning rates. Selection minimizes the mean final validation cross-entropy across seeds. Both rates are frozen before the deterministic refits and single final test pass per fit.

| Method | Rates tried | Selected | Test accuracy, mean ± sample SD |
|---|---|---:|---:|
| Plain SGD | 0.01, 0.05, 0.1 | 0.1 | 88.06% ± 1.00 pp |
| Adam | 0.0003, 0.001, 0.003 | 0.003 | 95.74% ± 0.42 pp |

![Measured validation loss across matched seeds](results/digits.png)

Variation here is across initialization and batch order on a fixed split. Both selected rates sit at a grid boundary. The result is specific to this budget and dataset. It cannot establish a general optimizer ranking or a natural-scene result.

## Update equations

Given the mini-batch gradient g, SGD subtracts lr × g. Adam maintains m = 0.9 m + 0.1 g and v = 0.999 v + 0.001 g². At step t it divides them by 1 - 0.9^t and 1 - 0.999^t respectively and subtracts lr × corrected_m / (sqrt(corrected_v) + 1e-8) elementwise. Changing only the learning rate cannot implement Adam.

## Intel natural scenes (unverified)

Obtain the [original data](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) separately. Put six matching class folders inside data/seg_train and data/seg_test. The new experiment reserves 20% of seg_train for validation and leaves seg_test for final scoring. It uses 32×32 images and stops on exact cross-split image duplication. Intel files were unavailable for the reported run.

~~~sh
python compare.py --intel data --out runs/intel
python train.py --data-dir data
streamlit run app.py
~~~

The last two commands are the separate Adam demo (default 64×64, up to 1,000 files per class). It uses validation from seg_train only. No demo weights, live deployment or current UI test are implied.
