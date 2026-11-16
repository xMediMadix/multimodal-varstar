# Data-driven characterisation of variable source light curves with multimodal representation learning

A self-supervised framework that turns photometric time series into compact, low-dimensional embeddings, without using any labels for training. Each source is seen through two complementary views: its raw light curve, processed by a Transformer encoder, and its generalised Lomb–Scargle (GLS) periodogram, processed by a one-dimensional ResNet. Both are trained jointly with the VICReg objective on split-half augmentations, in which every light curve is divided into two random halves that both span the full observing baseline. The resulting embeddings can be used for classification with simple linear models, for correlation with light curve properties such as amplitude, periodicity and asymmetry, and for exploring the structure of a variable source population. The framework is survey-agnostic and driven entirely by configuration files.

> **Note:** If you use this repository in your work, please cite our paper. Citation details are found [at the bottom of the file](#how-to-cite).

## Table of contents

- [Installation](#installation)
- [Repository layout](#repository-layout)
- [Tutorial on the demonstration dataset](#tutorial-on-the-demonstration-dataset)
  - [Getting the data](#getting-the-data)
  - [Tutorial: Use the released model](#tutorial-use-the-released-model)
  - [Tutorial: End-to-end training](#tutorial-end-to-end-training)
- [Using your own data](#using-your-own-data)
- [Notes](#notes)
- [How to cite](#how-to-cite)
- [Licence](#licence)
- [Contact](#contact)

## Installation

The code was developed and tested with Python 3.12 and PyTorch 2.11 on Linux, on an ASUS ROG Zephyrus G14 laptop with 32 GB of memory and an NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB). An NVIDIA GPU is recommended for training. Inference with the released model and the exploration tools also run on a CPU.

```bash
git clone https://github.com/xMediMadix/multimodal-varstar.git
cd multimodal-varstar

conda create -n mvarstar python=3.12
conda activate mvarstar

# PyTorch first, from the index matching your CUDA version (see pytorch.org)
pip install torch --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

All commands in this file are run from the repository root, with the `mvarstar` environment active.

## Repository layout

```
multimodal-varstar/
├── scripts/                     the entry points for every step of the workflow
│   ├── download_data.py         download the demonstration data and the released model
│   ├── prepare_data.py          preprocess light curves into the training format
│   ├── train.py                 train a model (or a batch of models), then evaluate it
│   ├── evaluate.py              re-evaluate finished runs, e.g. on the test split
│   ├── infer.py                 embed new light curves with a trained model, optionally classify them
│   └── explore.py               browse a latent space interactively in the browser
├── config/
│   ├── preprocessing_reference.yaml   every preprocessing option, documented
│   ├── training_reference.yaml        every training option, documented
│   └── tutorial/                      the short configs used in the tutorials below
├── src/                         the framework itself (data, models, losses, evaluation, explorer)
├── models/                      released models (created by the download)
├── data/                        input data (created by the download, or by you)
└── output/                      every run writes here
```

Every run directory contains a copy of the config it was run with, the merged configuration actually used, and a snapshot of the code, so any result can be traced back to exactly what produced it.

## Tutorial on the demonstration dataset

The tutorials use a small demonstration dataset drawn from the ZTF r-band sample of the paper. It is small enough to run every step much faster than on a full dataset, so you can get familiar with the workflow on real data.

- **[Use the released model](#tutorial-use-the-released-model)** shows how to embed and classify light curves with the model from the paper, without training anything.
- **[End-to-end training](#tutorial-end-to-end-training)** goes through every step on the demonstration dataset, from raw light curves to a trained model, its evaluation, inference on new data, and several configurations trained in a single command. It naturally takes longer than the first tutorial. If you eventually want to train the framework on your own data, follow this tutorial first to see how each step works, then read [Using your own data](#using-your-own-data).

Both tutorials end in the same interactive explorer and use the same inference sample, so their results can be compared directly.

### Getting the data

The demonstration data and the released model are archived on Zenodo ([10.5281/zenodo.24273504](https://doi.org/10.5281/zenodo.24273504)). Download them with:

```bash
python scripts/download_data.py
```

This creates:

```
data/demo/training/      catalogue.csv and lightcurves/, 6000 sources
data/demo/inference/     catalogue.csv and lightcurves/, 1200 sources
models/paper_ztf_r/      model_best.pt, config.json, preprocessing.yaml, latent_space.csv
```

The demonstration dataset covers 12 of the 14 classes of the paper, with the class labels of the ALeRCE broker (AGN, CEP, CVNova, DSCT, EA, EBEW, LPV, QSO, RRLab, RRLc, SNIa, YSO). Blazars and RS CVn variables are left out, because there are too few of them to sample. Each catalogue has the columns `file_name`, `ra`, `dec`, `class`, `period_gls`, `Q` and `M`, and each light curve file holds the ZTF columns `oid`, `mjd`, `mag`, `magerr`, `catflags` and `filtercode`.

- The **training set** holds 500 sources per class, drawn at random from the training and validation sources of the paper.
- The **inference set** holds 100 sources per class, drawn at random from the test sources of the paper. Neither the released model nor a model trained on the demonstration training set has seen them.

### Tutorial: Use the released model

**1. Preprocess the inference sample**

The raw light curves first have to be converted into the format the pipeline works with, prepared exactly the way the model's training data was.

```bash
python scripts/prepare_data.py --config config/tutorial/preprocess_demo_inference.yaml
```

This creates `data/processed/demo_inference/`. The log should report 1,200 sources kept and none rejected.

Open `data/processed/demo_inference/diagnostics/`. The `preprocessing_summary.png` figure summarises the whole run, and the `examples/` folders show, for a selection of sources, which observations each preprocessing step removed.

**2. Embed and classify the sources**

The released model now turns every light curve into a 64-dimensional embedding, and a linear classifier predicts its class.

```bash
python scripts/infer.py --run models/paper_ztf_r --dataset data/processed/demo_inference \
    --classify class --fit-on train
```

`--classify class` names the catalogue column to predict, here `class`. A linear classifier is fitted on that column in the latent space of the released model and applied to the new embeddings. `--fit-on train` fits it on the training sources of the paper only, while the inference sample is a subset of the paper's test sources.

The log should report that the preprocessing matches the training data, and a balanced accuracy of about **79–80%**, in line with the 77.1% the paper reports on its full 14-class test set. The released classifier knows 14 classes, so a few sources are predicted as Blazar or RS CVn. These count as errors, as the log explains. The confusion matrix shows the confusions discussed in the paper, between AGN and QSO, between Cepheids and RR Lyrae stars, and of young stellar objects with several other classes.

The log ends with a table of accuracy per **margin**, the difference between the two highest class probabilities. Accuracy rises steeply with the margin, to about 96% in the top band. On unlabelled data this is what makes the margin useful: predictions with a high margin can be trusted, and those with a low one are worth a look.

**3. Look at the output**

Everything is written to `output/inference/paper_ztf_r__demo_inference/<NNN_date>/`:

- `latent_space.csv` holds the 64 embedding dimensions, the UMAP coordinates, the catalogue columns and, with `--classify`, the predicted class, its probability and its margin for every source.
- `plots/` holds UMAP projections coloured by every column. Open `plots/class/` and `plots/class_pred/` and compare the true and the predicted classes. The colours are assigned separately in each plot, so the same class may appear in a different colour in the two. Compare the regions each class occupies rather than the colours. Then open `plots/amplitude/`, `plots/M/` and `plots/Q/` to see how these light curve properties vary across the embedding.
- `inference.json` and `infer.log` record what was run and its results.

**4. Explore the latent space**

The explorer opens the latent space in the browser, where you can inspect any source interactively.

```bash
python scripts/explore.py output/inference/paper_ztf_r__demo_inference/<NNN_date>
```

Open http://127.0.0.1:8060 in a browser. The UMAP projection can be coloured by any column and filtered by any label. Clicking a source shows its light curve, the two split-half views the model would be trained on, their phase folds and their periodograms. "Resplit" draws a new pair of views. Stop the explorer with Ctrl+C.

### Tutorial: End-to-end training

**1. Preprocess the training set**

The raw light curves of the training set are converted into the format the pipeline trains on, and divided into training, validation and test sets.

```bash
python scripts/prepare_data.py --config config/tutorial/preprocess_demo_training.yaml
```

This creates `data/processed/demo_training/`. The log should report 6,000 sources kept and none rejected, and a split of 350, 75 and 75 sources per class into training, validation and test sets. Labels never enter training. The split only serves to evaluate the model honestly: the validation set decides when training stops, and the test set is kept back for one final measurement.

Open the files in `data/processed/demo_training/diagnostics/examples/by_aggregation/`, ordered by how many observations were removed. Within each night, the magnitude-grid aggregation keeps one observation per 0.01 mag bin, so it removes only observations that lie very close to another one in magnitude. Sources with many same-night visits, such as Delta Scuti stars, can lose many points this way, while the observations that trace their variability are kept. The bin width was chosen in the paper with a period-recovery test against known OGLE periods, where it was found to help recover the period.

`config/tutorial/preprocess_demo_training.yaml` lists only the options this run uses. Every available option is documented in `config/preprocessing_reference.yaml`.

**2. Train the model**

The model is trained on the training set, without labels, and its embedding is evaluated at the end.

```bash
python scripts/train.py --config config/tutorial/train_demo.yaml
```

The run directory is printed at the start, `output/demo/<NNN_date>/`. One line is printed per epoch:

- `train` and `val` are the training and validation losses. Training stops when the validation loss has not improved for 6 epochs, and the best epoch is kept.
- `inv`, `lc_inv` and `pg_inv` are the invariance terms, measuring how close the two views of each source are, in the final embedding and in each branch.
- `std_min` is the smallest standard deviation of any embedding dimension across a batch. Ideally it stays above zero, since zero would mean a dimension has collapsed.

At the end the model embeds every source and evaluates the embedding with linear models only, cross-validated over the training and validation sources. The log should report a **balanced accuracy of about 74%** over the 12 classes. Below the classification, two tables relate the embedding to continuous quantities:

- **Source properties**, such as amplitude, period, the periodicity index Q and the asymmetry index M. The probe R^2 measures how well a linear model recovers each from the embedding. Expect high values for M and amplitude (around 0.9) and lower ones for the period (around 0.4).
- **Observational controls**, quantities that describe how a source was observed rather than how it varies, such as the number of observations or the median magnitude. Gradients in these are expected, because the classes themselves differ in brightness and sampling, so an embedding that separates the classes also orders them by these quantities. The **R2 in class** column fits the probe separately within each class, which removes what the classes already explain. Median magnitude and median error drop to near zero there, so their gradients come from the classes. The number of observations stays partly predictable within classes, which the paper discusses.

Open the run directory. `plots/class/` shows the UMAP projection coloured by class, at the monitored epochs and after training. The separation of the classes should improve from epoch to epoch, and the final projection should show recognisable, almost distinct groups. The paper reaches a clearer separation because it was trained on about five times as many sources. The other folders in `plots/` show the same projection coloured by each property and control. `evaluation_cv.json` holds all results, `summary.json` the headline numbers, and `train.log` everything printed to the console.

**3. Evaluate on the test split**

The test split, kept back so far, now gives the final, independent measurement of the trained model.

```bash
python scripts/evaluate.py output/demo/<NNN_date> --protocol test
```

During development, compare configurations by cross-validation only, and use the test split once, at the very end, on the configuration you have settled on. The log should report a test balanced accuracy close to the cross-validated one, about **74%**. Results are written to `evaluation_test.json` in the run directory.

**4. Apply the model to new data**

The trained model is now applied to the inference sample, as in the first tutorial. If you have not preprocessed it yet, do so first:

```bash
python scripts/prepare_data.py --config config/tutorial/preprocess_demo_inference.yaml
```

Then embed and classify it with your model:

```bash
python scripts/infer.py --run output/demo/<NNN_date> --dataset data/processed/demo_inference --classify class
```

The inference sample shares no source with the demonstration training set, so the classifier can be fitted on every source of the run, which is the default. The log should report a balanced accuracy of about **76%**, a few points below the released model, which was trained on about five times as many sources. Output goes to `output/inference/demo__demo_inference/<NNN_date>/`, organised as in the [first tutorial](#tutorial-use-the-released-model).

**5. Explore**

The explorer works on training runs and on inference outputs alike.

```bash
python scripts/explore.py output/demo/<NNN_date>
```

Take your time to explore the options it offers for analysing the latent space.

**6. Train several configurations in one command**

`train.py` also accepts a folder of configs, so you can train as many configurations as you like one after the other, without starting each by hand. Every config is validated before the first one starts, and a table comparing them is printed at the end. `config/tutorial/modality_comparison/` holds three configs that differ only in which branches are enabled: the light curve encoder alone, the periodogram encoder alone, and both together, the comparison the paper makes on the full dataset.

```bash
python scripts/train.py --config config/tutorial/modality_comparison/
```

This naturally takes longer than a single run. Results go to `output/modality_comparison/<NNN_date>/`, one directory per configuration plus `summary.csv`. The final table should show the combined model well ahead of either branch alone, at about **74%** against **53%** for each branch alone. The probe columns show why: the light curve branch recovers amplitude and M but hardly the period, while the periodogram branch recovers the period and Q but hardly M. Only the combination carries both.

## Using your own data

The framework needs two things from you: one light curve file per source, and a catalogue listing them.

**Light curves.** One CSV per source, with at least a time column and a magnitude column, and optionally an uncertainty and a quality flag column. The column names can be anything. You name them in the preprocessing config, and every other column is ignored, so no reformatting is needed. Any continuous time system works.

**Catalogue.** A CSV with the columns `file_name`, `ra` and `dec`. `file_name` is resolved relative to the light curve directory and may include subdirectories. Every other column is carried through and becomes available for colouring plots and for evaluation, so this is where class labels and any known properties belong. Labels are optional. Without them the framework still trains, embeds and plots, and evaluation reports the correlations with whatever numerical columns you provide.

**Configs.** Copy the tutorial configs and change the paths, or start from `config/preprocessing_reference.yaml` and `config/training_reference.yaml`, which document every option with its published value and when to change it. Any training option you leave out takes the published value. Before a long run, check a config with `--dry-run`, which validates it against your data and stops.

**Points to reconsider:**

- **Periodogram range and resolution.** `periodogram.p_min` and `p_max` set the period range, and `n_dense` the resolution of the dense grid. The paper used 200,000 grid points. The tutorial uses 100,000, which halves the training time for less than a point of accuracy.
- **Class imbalance.** If your labels are strongly imbalanced, enable `training.balanced_sampling`, which draws rare classes more often. Labels then only decide how often a source is drawn and never enter the loss, so training stays self-supervised.
- **Overlapping sources at inference.** If the data you classify with `infer.py --classify` may contain sources the model was trained or evaluated on, use `--fit-on train`.
- **Unlabelled inference data.** `infer.py --classify <column>` also works on data without labels. The predictions are then simply added to the output, each with its probability and margin.

## Notes

**Reproducibility.** Training is reproducible from the seed only up to GPU rounding. Two kernels used by PyTorch are not deterministic, memory-efficient attention in the light curve branch and the backward pass of adaptive max pooling in the periodogram branch, so two runs with the same seed drift apart slightly, typically by 0.01–0.02 in the correlation coefficients and by a fraction of a point in accuracy. The periodogram computation itself is bit-for-bit deterministic.

**Changes.** Changes to the code after its release are listed here, with their date and commit.

## How to cite

If you use this code or the released model, please cite:

> Madarász, M., Marton, G., & Audard, M. 2026, *Data-driven characterisation of variable source light curves with multimodal representation learning*, A&A, 715, A291, [doi:10.1051/0004-6361/202661648](https://doi.org/10.1051/0004-6361/202661648)

```bibtex
@ARTICLE{Madarasz2026,
       author = {{Madar{\'a}sz}, M. and {Marton}, G. and {Audard}, M.},
        title = "{Data-driven characterisation of variable source light curves with multimodal representation learning}",
      journal = {A\&A},
         year = 2026,
        month = nov,
       volume = {715},
          eid = {A291},
        pages = {A291},
          doi = {10.1051/0004-6361/202661648},
archivePrefix = {arXiv},
       eprint = {2610.29412}
}
```

The demonstration dataset and the released model are archived separately on Zenodo, [doi:10.5281/zenodo.24273504](https://doi.org/10.5281/zenodo.24273504).

## Licence

This code is released under the MIT licence, see [LICENSE](LICENSE). You are free to use, adapt and redistribute it, provided the copyright and licence notice are kept.

## Contact

Máté Madarász, madarasz.mate@csfk.org
