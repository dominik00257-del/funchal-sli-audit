# funchal-sli-audit

Data and code for the paper on technical attrition and acquisition artefacts in
crowdsourced street-level imagery, with an application to ground-floor change in
the Zona Velha of Funchal, Madeira, observed in 2018 and 2023 through Mapillary.

## What is here

    data/      pair-level datasets, both independent codings, derived differences
    code/      reprojection, epoch-leakage classifier, selection-aware permutation test

Source images are **not** redistributed. They remain under the Mapillary platform
licence and can be retrieved with the image identifiers in `data/pairs_v2.1_45.csv`
(`img18`, `pano23`).

## Data files

| file | rows | content |
|---|---|---|
| `pairs_v2.1_45.csv` | 67 | geometric candidate pairs, image ids, camera azimuths, separation |
| `meta_render41.csv` | 82 | render metadata for the 41 technically admissible pairs |
| `zbior_analityczny_30par.csv` | 60 | the 30 analysed pairs, group labels, pre-coding flags |
| `anotacja_AI.csv`, `anotacja_moja.csv` | 60 each | the two independent codings of the eight attributes |
| `delty_dwa_kodowania.csv` | 30 | within-pair differences per coder, consensus input to estimation |
| `DECYZJE_przed_kodowaniem.json` | — | matching criteria and decisions fixed before coding |

Column names and the group labels (`os` = intervention axis, `kontrola` = control)
are in Polish; the codebook mapping them to the English attribute names in the
paper is available from the authors on request, together with the blinding key.

## Reproducing the reported numbers

    cd code
    python selection_aware_test.py
    python epoch_leakage.py --frames /path/to/retrieved/frames

`selection_aware_test.py` reproduces +0.60 SD (p = 0.0008, two-sided) for the
a-priori index and +0.57 SD (p = 0.039, one-sided) for the selection-aware test.
`epoch_leakage.py` reproduces 64.6 % overall accuracy (62.5 % treated, 65.2 %
control) with folds defined by pair.

## Licence

Code: MIT (`LICENSE`). Derived data: CC BY 4.0 (`data/LICENSE-data`).

## Citation

Archived release: DOI to be added on publication.

## Expected output

Reproduced on the archived data with Python 3 (`numpy`, `pandas`, `scikit-learn`, `Pillow`):

`code/selection_aware_test.py` (B = 20000 permutations, seed 2026)

    [selection replayed inside permutation] DiD = +0.57  p = 0.0393  (one-sided)
    [a-priori, five components]             DiD = +0.60  p = 0.0008  (two-sided)
       bootstrap 95% CI: [0.25, 1.01]

`code/epoch_leakage.py` (logistic classifier on four texture statistics,
folds by pair, preprocessing fitted inside the training fold)

    overall 64.6 % (53/82), intervention axis 62.5 % (10/16), control 65.2 % (43/66)

`code/reproject.py` requires a Mapillary API token in the environment variable
`MAPILLARY_TOKEN` and downloads source panoramas, so it is the only script that
needs network access. The constants `BIT` and `PANO_YAW_OFFSET` are zero: the
`cam23` column in `data/pairs_v2.1_45.csv` is already corrected for the mounting
geometry of the 2023 capture rig.

Source frames are not redistributed. Each row in `data/meta_render41.csv` and
`data/zbior_analityczny_30par.csv` carries the Mapillary image identifier
(`img_id`); the imagery itself is retrieved through the Mapillary API with a
token supplied in `MAPILLARY_TOKEN`. Signed, expiring download URLs were
removed from the archived tables on purpose.
