import os
import re
from functools import lru_cache
from pathlib import Path
from pickle import dump
import pandas as pd
import numpy as np
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

SMILES_PATTERN = re.compile(
    r"(\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|"
    r"\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%\d{2}|\d)"
)
DTYPES = {
    "smiles": "string",
    "MW": "float32",
    "ALOGP": "float32",
    "HBA": "int16",
    "HBD": "int16",
    "PSA": "float32",
    "ROTB": "int16",
    "AROM": "int16",
    "ALERTS": "int16",
    "qed_rdkit": "float32",
    "qed_file": "float32",
    "logP_file": "float32",
    "SAS_file": "float32",
}
TAG_COLS = ["HBA", "HBD", "ROTB", "AROM"]

DATA_PATH = "data/zinc250k_qed_properties.csv"


@lru_cache(maxsize=1)
def load_frame(path=DATA_PATH):
    """The dataset, read on first use.

    Loaded lazily because app.py imports this module only for the tokenizers,
    and reading 32 MB of CSV it never touches delayed every app start.
    """
    return pd.read_csv(path, dtype=DTYPES)


def __getattr__(name):
    """Keep `doc2vec.df` working for callers, without reading it at import."""
    if name == "df":
        return load_frame()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def tokenize(smiles: str) -> list[str]:
    tokens = SMILES_PATTERN.findall(smiles)
    if "".join(tokens) != smiles:
        raise ValueError(f"Could not fully tokenize SMILES: {smiles!r}")
    return tokens
 
def morgan_sentence(smiles: str, radius: int = 2) -> list[str]:
    """Mol2Vec-style tokens: each atom's Morgan identifier at radius 0..radius.

    Characters in a SMILES string carry no structural meaning on their own, and
    the same molecule has many valid spellings, so a model trained on them
    learns string context rather than structure. Morgan identifiers are hashes
    of an atom plus its neighbourhood, so two molecules that share a
    substructure share tokens outright, which is what makes their vectors
    similar. Ordered atom by atom, radius 0 first (Jaeger et al. 2018).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles!r}")
    info: dict = {}
    AllChem.GetMorganFingerprint(mol, radius, bitInfo=info)
    ids = {(atom, r): ident for ident, hits in info.items() for atom, r in hits}
    return [str(ids[(atom, r)])
            for atom in range(mol.GetNumAtoms())
            for r in range(radius + 1)
            if (atom, r) in ids]


def randomized_smiles(smiles: str, n: int, seed: int = 0) -> list[str]:
    """n valid spellings of the same molecule, by randomising atom order.

    Atom ordering in a SMILES string is arbitrary, so a character-level model
    partly learns the spelling rather than the molecule. Training on several
    spellings that share one tag forces the tag vector toward what they have in
    common. Pointless for Morgan tokens, which are already order-invariant.
    """
    if n <= 1:
        return [smiles]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [smiles]
    try:
        return list(Chem.MolToRandomSmilesVect(mol, n, randomSeed=seed))
    except AttributeError:                      # older rdkit
        return [Chem.MolToSmiles(mol, canonical=False, doRandom=True) for _ in range(n)]


def scaffold_tag(smiles: str) -> str | None:
    """`scaf_<Murcko scaffold>`, the tag shared by molecules of one framework.

    Molecules that share a tag are pulled together, so tagging by scaffold
    encodes structural kinship directly. The prefix keeps the tag from parsing
    as a SMILES string, so code that filters model.dv to real molecules skips it.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        core = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return None
    return f"scaf_{core}" if core else None


TOKENIZERS = {"smiles": tokenize, "morgan": morgan_sentence}

# The original settings, kept so the first model can be reproduced exactly.
LEGACY_KNOBS = dict(vector_size=100, window=5, epochs=10, min_count=1, dm=1, sample=0)

# PV-DBOW (dm=0) compares documents better than PV-DM; 10 epochs over 250k
# documents is short; and sample=0 lets ubiquitous tokens dominate every
# context, so frequent ones are downsampled instead.
TUNED_KNOBS = dict(vector_size=100, window=5, epochs=50, min_count=3, dm=0,
                   dbow_words=0, sample=1e-4, negative=5)


def create_tagged_documents_list(df, tag_cols=TAG_COLS, include_smiles=True,
                                 tokenizer=tokenize, n_augment=1,
                                 scaffold_tags=False, seed=0):
    docs = []
    for row in df.itertuples(index=False):
        tags = [row.smiles] if include_smiles else []
        tags.extend(f"{col}_{getattr(row, col)}" for col in tag_cols)
        if scaffold_tags:
            tag = scaffold_tag(row.smiles)
            if tag:
                tags.append(tag)
        for spelling in randomized_smiles(row.smiles, n_augment, seed):
            docs.append(TaggedDocument(words=tokenizer(spelling), tags=tags))
    return docs

def create_model(tagged_documents_list: list, vector_size: int = 2, **knobs):
    settings = {**LEGACY_KNOBS, **knobs, "vector_size": vector_size}
    return Doc2Vec(tagged_documents_list, **settings)

def train_model(tokens="morgan", out=None, knobs=None, force=False, workers=None,
                limit=None, n_augment=1, scaffold_tags=False, tag_cols=TAG_COLS):
    """Train a Doc2Vec model and save it.

    tokens: "morgan" for substructure identifiers, "smiles" for the original
            character tokens.
    out:    where to write the pickle. Defaults to "model_morgan" or "model",
            and an existing file is never overwritten without force=True, so
            the model you already have stays put.
    """
    tokenizer = TOKENIZERS[tokens]
    settings = {**(TUNED_KNOBS if knobs is None else knobs)}
    settings["workers"] = workers or os.cpu_count() or 3
    path = Path(out or ("model" if tokens == "smiles" else f"model_{tokens}"))
    if path.exists() and not force:
        raise SystemExit(f"{path} exists; pass force=True (or --force) to replace it")

    frame = load_frame() if limit is None else load_frame().head(limit)
    print(f"tokens={tokens}  molecules={len(frame):,}  augment={n_augment}  "
          f"scaffold_tags={scaffold_tags}  -> {path}")
    print("settings:", {k: v for k, v in settings.items() if k != "workers"})

    if n_augment > 1 and tokens == "morgan":
        print("note: Morgan tokens are order-invariant, so augmentation only "
              "repeats each molecule; it is meant for SMILES tokens.")
    tagged_documents = create_tagged_documents_list(
        frame, tag_cols=tag_cols, tokenizer=tokenizer, n_augment=n_augment,
        scaffold_tags=scaffold_tags)
    lengths = np.array([len(d.words) for d in tagged_documents])
    print(f"tokens per molecule: mean {lengths.mean():.1f}, max {lengths.max()}")

    vector_size = settings.pop("vector_size", 100)
    model = create_model(tagged_documents, vector_size=vector_size, **settings)

    print("vocabulary:", len(model.wv), " document tags:", len(model.dv))
    print("vector std:", model.dv.vectors.std())

    with open(path, "wb") as openfile:
        dump(model, openfile)
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return model


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Train molecule vectors.")
    p.add_argument("--tokens", choices=sorted(TOKENIZERS), default="morgan",
                   help="substructure identifiers (default) or SMILES characters")
    p.add_argument("--out", default=None, help="output path for the pickled model")
    p.add_argument("--legacy", action="store_true",
                   help="use the original settings instead of the tuned ones")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--limit", type=int, default=None,
                   help="train on the first N molecules only (for a quick check)")
    p.add_argument("--augment", type=int, default=1, metavar="N",
                   help="train on N randomised SMILES spellings per molecule")
    p.add_argument("--scaffold-tags", action="store_true",
                   help="tag each molecule with its Murcko scaffold")
    p.add_argument("--no-property-tags", action="store_true",
                   help="drop the HBA/HBD/ROTB/AROM tags")
    p.add_argument("--force", action="store_true", help="overwrite an existing model file")
    args = p.parse_args()

    knobs = dict(LEGACY_KNOBS if args.legacy else TUNED_KNOBS)
    if args.epochs:
        knobs["epochs"] = args.epochs
    train_model(tokens=args.tokens, out=args.out, knobs=knobs, force=args.force,
                workers=args.workers, limit=args.limit, n_augment=args.augment,
                scaffold_tags=args.scaffold_tags,
                tag_cols=[] if args.no_property_tags else TAG_COLS)
