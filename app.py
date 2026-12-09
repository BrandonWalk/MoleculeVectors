from pickle import load
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from rdkit import Chem
from rdkit.Chem import QED, Draw, AllChem, rdFMCS
from doc2vec import tokenize

GROUPS = {"Hydroxyl": "O", "Amine": "N", "Carboxylic acid": "C(=O)O", "Amide": "C(=O)N", "Nitro": "[N+](=O)[O-]", "Fluoro": "F", "Chloro": "Cl"}

@st.cache_resource
def load_model():
    with open("model", "rb") as openfile:
        return load(openfile)

model = load_model()
# CC1(C)SC2C(N)C(=O)N2C1C(=O)O

def infer(smi):
    model.random = np.random.RandomState(model.seed)
    return model.infer_vector(tokenize(smi), epochs=200)

@st.cache_resource
def fit_pca():
    X = model.dv.vectors
    mu = X.mean(0)
    _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    var = s**2 / (s**2).sum() * 100
    print(f"PC1: {var[0]:.2f}%, PC2: {var[1]:.2f}%")
    return mu, Vt[:2].T

@st.cache_resource
def group_vecs():
    out = {}
    tags = list(model.dv.index_to_key)
    mols = {t: Chem.MolFromSmiles(t) for t in tags}
    for g, smi in GROUPS.items():
        p = Chem.MolFromSmarts(smi)
        hit = [t for t in tags if mols[t] is not None and mols[t].HasSubstructMatch(p)]
        miss = [t for t in tags if mols[t] is not None and not mols[t].HasSubstructMatch(p)]
        if hit and miss:
            out[g] = model.dv[hit].mean(0) - model.dv[miss].mean(0)
    return out

def arrow(a, b, name, ax):
    d = pd.DataFrame({"PC1": [a[0], b[0]], "PC2": [a[1], b[1]], "name": name})
    enc = dict(x=alt.X("PC1", scale=ax), y=alt.Y("PC2", scale=ax), color="name")
    ang = float((90 - np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))) % 360)
    return alt.Chart(d).mark_line().encode(**enc) + alt.Chart(d.tail(1)).mark_point(shape="triangle", filled=True, size=200, angle=ang).encode(**enc)

st.title("SMILES vectors")

def show(smi, label, ref=None):
    mol = Chem.MolFromSmiles(smi)
    if ref is None:
        AllChem.Compute2DCoords(mol)
    else:
        mcs = rdFMCS.FindMCS([ref, mol], completeRingsOnly=True, ringMatchesRingOnly=True, timeout=5)
        try:
            AllChem.GenerateDepictionMatching2DStructure(
                mol, ref, refPatt=Chem.MolFromSmarts(mcs.smartsString), acceptFailure=True)
        except ValueError:
            AllChem.Compute2DCoords(mol)
    st.subheader(label)
    st.image(Draw.MolToImage(mol, size=(300, 200)))
    st.write(smi)
    st.write(QED.properties(mol)._asdict() | {"QED": QED.qed(mol)})
    return mol

smiles = st.text_input("Input SMILES string:", placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O").strip()
groups = [g for g in GROUPS if st.checkbox(g)]
searched = st.button("Find")

if Chem.MolFromSmiles(smiles):
    hits = []
    if searched:
        vec = model.dv[smiles] if smiles in model.dv else infer(smiles)
        vec = vec / np.linalg.norm(vec) * np.median(np.linalg.norm(model.dv.vectors, axis=1))
        gv = group_vecs()
        deltas = {g: 3 * gv[g] for g in groups if g in gv}
        for g, d in deltas.items():
            hits.append((g, *next((t, sim) for t, sim in model.dv.similar_by_vector(vec + d, topn=50) if t != smiles and Chem.MolFromSmiles(t))))

    cols = st.columns(1 + len(hits))
    with cols[0]:
        ref = show(smiles, "Starting molecule")
    for col, (g, tag, sim) in zip(cols[1:], hits):
        with col:
            show(tag, f"{g}: similarity {sim:.3f}", ref)

    if searched:
        mu, W = fit_pca()
        tip = (vec - mu) @ W
        ends = {g: tip + d @ W for g, d in deltas.items()}
        m = float(np.abs([tip, *ends.values()]).max()) * 1.2
        ax = alt.Scale(domain=[-m, m])
        chart = arrow([0, 0], tip, "input", ax)
        for g, e in ends.items():
            chart += arrow(tip, e, g, ax)
        st.altair_chart(chart.properties(width=400, height=400))