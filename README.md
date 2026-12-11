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
