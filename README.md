# IgAN pathomics

Compact reference implementation of nested validation for a clinical–pathomics
prognostic model. The demo generates random arrays in memory. No patient data,
identifiers, slide images or trained weights are included or exported.

## Workflow

- **Inputs:** aligned patch-feature bags, the race-free IIgAN-PT linear predictor,
  follow-up in months and event status (1 = event, 0 = censored).
- **Development:** repeat five-fold cross-validation three times. Within each
  outer training set, select the encoder and gated-attention MIL configuration
  by three-fold inner validation. Fit the scaler and composite Cox model
  (fixed penalty 0.03) using the clinical predictor and inner cross-fitted
  image scores. Refit MIL on the outer training set and predict the held-out fold.
- **Internal C-index:** compute Harrell’s C separately in each of the 15 outer
  test folds and take the unweighted mean. Paired bootstrap draws resample
  subjects jointly across models and repeats, keeping predictions fixed.
- **External validation:** apply a separately fitted, locked development model
  and calculate C across the external cohort. The example also illustrates
  48-month IPCW AUC and a paired bootstrap comparison against the clinical model.

## Run (Python 3.10+)

```sh
python -m pip install numpy scikit-learn
python -B demo.py
```

The default run checks splitting and evaluation with simple stand-ins.
To exercise the MIL and Cox models on small synthetic bags:

```sh
python -m pip install -r requirements.txt
python -B demo.py --train
```

This repository provides a streamlined, de-identified reference implementation of the core nested cross-validation, MIL-Cox modelling, and paired bootstrap evaluation workflow described in the manuscript. Upstream WSI tiling and feature extraction rely on the official open-source repositories of the respective pathology foundation models. Because patient clinical records and biopsy whole-slide images cannot be shared publicly under institutional ethics approval, the demo uses in-memory synthetic arrays to illustrate the end-to-end modelling and evaluation steps rather than reproducing the published clinical figures.
