from pickle import load
import streamlit as st
from rdkit import Chem
from rdkit.Chem import QED, Draw, AllChem, rdFMCS
from doc2vec import tokenize

@st.cache_resource
def load_model():
    with open("model", "rb") as openfile:
        return load(openfile)

model = load_model()

st.title("SMILES vectors")

def show(smi, label, ref=None):
    mol = Chem.MolFromSmiles(smi)
    if ref is None:
        AllChem.Compute2DCoords(mol)
    else:
        mcs = rdFMCS.FindMCS([ref, mol], completeRingsOnly=True, ringMatchesRingOnly=True, timeout=5)
        AllChem.GenerateDepictionMatching2DStructure(
            mol, ref, refPatt=Chem.MolFromSmarts(mcs.smartsString), acceptFailure=True)
    st.subheader(label)
    st.image(Draw.MolToImage(mol, size=(300, 200)))
    st.write(smi)
    st.write(QED.properties(mol)._asdict() | {"QED": QED.qed(mol)})
    return mol

smiles = st.text_input("Input SMILES string:", placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O").strip()
prop = st.selectbox("Property", ["HBA", "HBD", "ROTB", "AROM"])
target = st.number_input("Target value", 0, 20, 3)
n = st.slider("Results", 1, 5, 3)
searched = st.button("Find")

if Chem.MolFromSmiles(smiles):
    hits = []
    if searched:
        vec = model.dv[smiles] if smiles in model.dv else model.infer_vector(tokenize(smiles))
        for tag, sim in model.dv.similar_by_vector(vec, topn=2000):
            mol = Chem.MolFromSmiles(tag)
            if tag == smiles or mol is None or getattr(QED.properties(mol), prop) != target:
                continue
            hits.append((tag, sim))
            if len(hits) == n:
                break

    cols = st.columns(1 + len(hits))
    with cols[0]:
        ref = show(smiles, "Starting molecule")
    for col, (tag, sim) in zip(cols[1:], hits):
        with col:
            show(tag, f"similarity {sim:.3f}", ref)

    if searched and not hits:
        st.warning(f"No molecule with {prop} = {target} among the 2000 nearest.")