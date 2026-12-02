import re
from pickle import dump
import pandas as pd
import numpy as np
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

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

df = pd.read_csv("data/zinc250k_qed_properties.csv", dtype=DTYPES)


def tokenize(smiles: str) -> list[str]:
    tokens = SMILES_PATTERN.findall(smiles)
    if "".join(tokens) != smiles:
        raise ValueError(f"Could not fully tokenize SMILES: {smiles!r}")
    return tokens
 
def create_tagged_documents_list(df, tag_cols=TAG_COLS, include_smiles=True):
    docs = []
    for row in df.itertuples(index=False):
        tags = [row.smiles] if include_smiles else []
        tags.extend(f"{col}_{getattr(row, col)}" for col in tag_cols)
        docs.append(TaggedDocument(words=tokenize(row.smiles), tags=tags))
    return docs

def create_model(tagged_documents_list: list, vector_size: int = 2):
    return Doc2Vec(tagged_documents_list, vector_size=vector_size, window = 5, epochs = 100, min_count = 1, dm = 1, sample = 0)

def train_model():
    tagged_documents = create_tagged_documents_list(df)
    model = create_model(tagged_documents, vector_size=100)

    print(model.dv.vectors.std())
    print(np.mean(model.dv.vectors, axis=0))
    print(model.dv.most_similar(model.dv['HBA_1'], topn=5))

    with (open("model", "wb")) as openfile:
        dump(model, openfile)

    #dv_hba1 = model.dv['HBA_1']

    #start_vector = model.infer_vector(tokenize("CC(C)(C)c1ccc2occ(CC(=O)Nc3ccccc3F)c2c1"))

    #closest_words = model.dv.similar_by_vector(start_vector - dv_hba1, topn=5)

    #for word, score in closest_words:
    #    print(f"{word}: {score:.4f}")

train_model()