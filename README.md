# Molecule Vectors

Pei Yu Hsueh
Brandon Walker

## Set Up

`pipenv install`

## Run

Run the app:  
`pipenv run app`

Retrain the model on substructure tokens (Morgan identifiers, tuned settings),
writing `model_morgan` and leaving the existing `model` alone:  
`pipenv run train`

Reproduce the original SMILES-character model instead:  
`pipenv run train-legacy`

Other options: `--augment N` (train on N randomised SMILES spellings per
molecule, sharing one tag), `--scaffold-tags` (tag each molecule with its Murcko
scaffold), `--no-property-tags` (drop the HBA/HBD/ROTB/AROM tags),
`--tokens smiles|morgan`, `--legacy`, `--epochs N`, `--limit N`
(train on the first N molecules for a quick check), `--out PATH`, `--force`
(replace an existing model file; without it an existing file is never
overwritten).

To switch which model the app loads, set `MODEL_FILE` and `MODEL_TOKENS` at the
top of `app.py` — the two must match, since a model trained on Morgan
identifiers cannot read SMILES characters.

On a 20,000-molecule subset, measured against ECFP4 Tanimoto:

| tokens / settings | correlation with Tanimoto | top-10 neighbour Tanimoto | same Murcko scaffold |
|---|---:|---:|---:|
| SMILES characters, original settings | +0.115 | 0.151 | 1.0% |
| SMILES characters, tuned settings | +0.289 | 0.171 | 0.8% |
| Morgan substructures, tuned settings | +0.378 | 0.311 | 7.1% |

Random molecule pairs average 0.120 Tanimoto, so the first two rows retrieve
neighbours barely distinguishable from chance.

## App controls

Two radio buttons sit above **Find**:

- **Functional-group vector** — how the step for a checked group is built. The
  *averaged difference* is the mean of molecules containing the group minus the
  mean of those without. The *plain functional group vector* is that group's own embedding,
  normalised to a fixed step because raw it runs 2-8 in length against a median
  molecule vector of 0.7, which would swamp the molecule it is added to. Over 60
  cases where the group was absent from the starting molecule, the nearest
  molecule found actually contained the requested group 86.7% of the time with
  the averaged difference and 23.3% with the plain vector, so the difference
  vector is the default.
In the 3D plot, a solid arrow runs from the starting molecule to the point its
group vector aims at, marked `x`. That point is a location in the embedding, not
a molecule, so the solubility model cannot score it: its height is the starting
molecule's predicted logS plus a linear estimate of the shift (a ridge fit from
embedding to predicted logS, tracking the model at about +0.79). Only the shift
is estimated, never the absolute height, because the fit is off by roughly 2.8
logS on an inferred vector. A dotted line continues to the nearest real
molecule, which lies wherever the dataset happens to have one, at its own
predicted logS.

- **Third axis of the PCA plot** — PC1 and PC2 stay on the horizontal axes.
  Height is either *predicted logS*, the model's output in log10(mol/L), or the
  *embedding direction fitted to logS*, the molecule's position along the ridge
  direction fitted to that prediction (correlation +0.48), which keeps all three
  axes as projections of the same space. Neither is a measurement: of 40,000
  ZINC molecules sampled, 5 appear in AqSolDB, so there are no experimental
  values to plot. Note that logS is aqueous solubility and is unrelated to the
  Crippen `ALOGP` shown on the molecule cards.