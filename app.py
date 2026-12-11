from pickle import load
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from rdkit import Chem
from rdkit.Chem import QED, Draw, AllChem, rdFMCS
from doc2vec import tokenize, TOKENIZERS

st.set_page_config(page_title="SMILES vectors", layout="wide")

# Which trained model to use, and the tokenizer it was trained with. The pair
# must match: a model trained on Morgan identifiers cannot read SMILES
# characters. "model" is the original; "model_morgan" comes from
# `pipenv run train` (see doc2vec.py).
MODEL_FILE, MODEL_TOKENS = "model_morgan", "morgan"

GROUPS = {"Hydroxyl": "O", "Amine": "N", "Carboxylic acid": "C(=O)O", "Amide": "C(=O)N", "Nitro": "[N+](=O)[O-]", "Fluoro": "F", "Chloro": "Cl"}

@st.cache_resource
def load_model(path=MODEL_FILE):
    with open(path, "rb") as openfile:
        return load(openfile)

model = load_model()

def infer(smi):
    model.random = np.random.RandomState(model.seed)
    return model.infer_vector(TOKENIZERS[MODEL_TOKENS](smi), epochs=200)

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

GROUP_DIFF = "averaged difference"
GROUP_PLAIN = "plain functional group"

@st.cache_resource
def group_plain_vecs():
    """Each functional group embedded directly, as a document of its own tokens.

    Raw, these run 2-8 in length against a median molecule vector of about 0.7,
    partly because inferring from two or three tokens is unstable, so a group
    would swamp the molecule it is added to. Each is normalised to a fixed step
    instead, which leaves the direction - the thing that differs between this
    and the averaged difference - intact.

    A group whose tokens are all absent from the vocabulary is left out: a
    single O, N, F or Cl atom never occurs on its own in the dataset, so with
    Morgan tokens there is nothing to infer from and the vector would be noise.
    """
    step = 0.6 * float(np.median(np.linalg.norm(model.dv.vectors, axis=1)))
    out = {}
    for g, smi in GROUPS.items():
        try:
            tokens = TOKENIZERS[MODEL_TOKENS](smi)
        except ValueError:
            continue
        if not any(t in model.wv for t in tokens):
            continue
        v = model.dv[smi] if smi in model.dv else infer(smi)
        norm = float(np.linalg.norm(v))
        if norm > 0:
            out[g] = v / norm * step
    return out

@st.cache_resource
def solubility_model():
    """Transformer ensemble from the solubility_prediction repo, or None if absent."""
    try:
        from solubility import load_model
        return load_model()
    except Exception as exc:
        print("solubility model unavailable:", exc)
        return None

@st.cache_data(show_spinner=False)
def predict_logS(smi):
    """Plain floats, because st.cache_data pickles whatever it stores."""
    sol = solubility_model()
    if sol is None:
        return None
    pred = sol.predict(smi)
    if pred is None:
        return None
    return {"logS": pred.logS, "spread": pred.spread, "mol_per_L": pred.mol_per_L}

@st.cache_resource(show_spinner="Predicting solubility across the embedding space...")
def solubility_sample(n=3000, seed=0):
    """Dataset molecules with their embedding vector and predicted logS."""
    sol = solubility_model()
    if sol is None:
        return None
    rng = np.random.default_rng(seed)
    keys = list(model.dv.index_to_key)
    smiles_, vecs, logs = [], [], []
    for i in rng.permutation(len(keys)):
        tag = keys[i]
        if Chem.MolFromSmiles(tag) is None:
            continue
        out = sol.predict(tag)
        if out is None:
            continue
        smiles_.append(tag)
        vecs.append(model.dv[tag])
        logs.append(out.logS)
        if len(logs) >= n:
            break
    return {"smiles": smiles_, "vecs": np.array(vecs), "logS": np.array(logs)}

@st.cache_resource(show_spinner=False)
def logS_estimator():
    """Ridge fit from embedding vector to predicted logS.

    The point `molecule + group vector` is a location in the embedding, not a
    molecule, so the solubility model - which reads a molecular graph - cannot
    score it. This linear fit can, approximately: it is the only way to give
    that point a height on the logS axis. Returns (weights, x_mean, y_mean,
    correlation), the last so the plot can say how much the estimate is worth.
    """
    sample = solubility_sample()
    if sample is None:
        return None
    X = sample["vecs"]; y = sample["logS"]
    Xc = X - X.mean(0); yc = y - y.mean()
    w = np.linalg.solve(Xc.T @ Xc + 1e-2 * np.eye(Xc.shape[1]), Xc.T @ yc)
    return w, X.mean(0), float(y.mean()), float(np.corrcoef(Xc @ w, yc)[0, 1])

def logS_shift(delta):
    """How much a step through the embedding changes logS, approximately.

    Only the change is estimated, never the absolute height: the fit is off by
    about 2.8 logS on an inferred vector like a typed-in molecule, because it
    was fitted on trained tag vectors. Anchoring the arrow at the model's own
    prediction and adding w . delta cancels that offset. The fit is linear, so
    a given group shifts every molecule by the same amount.
    """
    est = logS_estimator()
    return None if est is None else float(delta @ est[0])

Z_LOGS = "predicted logS"
Z_TITLE = "predicted logS (log10 mol/L)"

@st.cache_resource(show_spinner=False)
def solubility_cloud():
    """Sampled molecules on PC1/PC2, with their predicted logS as height."""
    sample = solubility_sample()
    if sample is None:
        return None
    mu, W = fit_pca()
    P = (sample["vecs"] - mu) @ W
    return pd.DataFrame({"PC1": P[:, 0], "PC2": P[:, 1],
                         Z_LOGS: sample["logS"].round(2), "smiles": sample["smiles"]})

def place(smi):
    """A molecule's (PC1, PC2, predicted logS), or None if it is not a dataset tag."""
    if smi not in model.dv:
        return None
    pred = predict_logS(smi)
    if pred is None:
        return None
    mu, W = fit_pca()
    p = (model.dv[smi] - mu) @ W
    return {"PC1": float(p[0]), "PC2": float(p[1]),
            "z": pred["logS"], "logS": pred["logS"]}

_LAYOUT = dict(
    height=620, margin=dict(l=0, r=0, t=10, b=0),
    legend=dict(orientation="h", yanchor="bottom", y=-0.08),
    scene=dict(xaxis_title="PC1 (19.6% var)", yaxis_title="PC2 (13.4% var)",
               zaxis_title=Z_TITLE),
)

def scatter_3d(cloud, start, start_smiles, group_points):
    """PC1 x PC2 x predicted logS.

    Each checked group draws an arrow from the starting molecule to
    `molecule + group vector`: a point in the embedding, which is what the group
    vector actually does. The molecule retrieved near that point is marked
    separately, since it sits wherever the dataset happens to have one.
    """
    import plotly.graph_objects as go

    palette = ["#e45756", "#4c78a8", "#54a24b", "#b279a2", "#ff9da6", "#9d755d", "#eeca3b"]
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=cloud["PC1"], y=cloud["PC2"], z=cloud[Z_LOGS], mode="markers",
        name="dataset", hovertext=cloud["smiles"], hoverinfo="text+z",
        marker=dict(size=2.2, opacity=0.45, color=cloud[Z_LOGS], colorscale="Viridis",
                    colorbar=dict(title="predicted<br>logS", len=0.6)),
    ))
    if start is None:
        return fig.update_layout(_LAYOUT)
    fig.add_trace(go.Scatter3d(
        x=[start["PC1"]], y=[start["PC2"]], z=[start["z"]], mode="markers",
        name="starting molecule", hovertext=[start_smiles], hoverinfo="text+z",
        marker=dict(size=9, color="crimson", symbol="diamond",
                    line=dict(width=1, color="black")),
    ))
    for n, (group, tip, hit, tag, sim) in enumerate(group_points):
        colour = palette[n % len(palette)]
        # the group vector itself: start molecule -> point in space
        fig.add_trace(go.Scatter3d(
            x=[start["PC1"], tip["PC1"]], y=[start["PC2"], tip["PC2"]],
            z=[start["z"], tip["z"]], mode="lines+markers",
            name=f"+ {group}", legendgroup=group,
            hovertext=[start_smiles,
                       f"+ {group}: logS {tip['z']:+.2f}, a shift of "
                       f"{tip['shift']:+.2f} (estimated)"],
            hoverinfo="text", line=dict(width=6, color=colour),
            marker=dict(size=[0, 7], color=colour, symbol="x"),
        ))
        if hit is not None:
            # and the molecule actually found near it, at its own predicted logS
            fig.add_trace(go.Scatter3d(
                x=[tip["PC1"], hit["PC1"]], y=[tip["PC2"], hit["PC2"]],
                z=[tip["z"], hit["z"]], mode="lines+markers",
                name=f"{group}: nearest molecule (logS {hit['logS']:+.2f})",
                legendgroup=group, showlegend=False,
                hovertext=[f"+ {group} (estimated)",
                           f"{tag}\nsimilarity {sim:.3f}, logS {hit['logS']:+.2f}"],
                hoverinfo="text", line=dict(width=2, color=colour, dash="dot"),
                marker=dict(size=[0, 6], color=colour, symbol="circle",
                            line=dict(width=1, color="black")),
            ))
    return fig.update_layout(_LAYOUT)

def arrow(a, b, name, ax, labels=("PC1", "PC2")):
    d = pd.DataFrame({"PC1": [a[0], b[0]], "PC2": [a[1], b[1]], "name": name})
    enc = dict(x=alt.X("PC1", scale=ax, title=labels[0]),
               y=alt.Y("PC2", scale=ax, title=labels[1]), color="name")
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
    pred = predict_logS(smi)
    if pred is not None:
        st.write(f"**predicted logS {pred['logS']:.2f}** ± {pred['spread']:.2f}"
                 f"  ({pred['mol_per_L']:.1e} mol/L)")
    return mol

smiles = st.text_input("Input SMILES string:", placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O").strip()
groups = [g for g in GROUPS if st.checkbox(g)]
group_mode = st.radio("Functional-group vector", [GROUP_DIFF, GROUP_PLAIN], horizontal=True,
                      help="How the step for a checked group is built: the mean of "
                           "molecules containing it minus the mean of those without "
                           "(your original), or the functional group's own "
                           "embedding. The plain functional group vector is "
                           "normalised to a fixed step, so only its direction "
                           "differs. Press Find to apply.")
searched = st.button("Find")

if Chem.MolFromSmiles(smiles):
    hits = []
    if searched:
        vec = model.dv[smiles] if smiles in model.dv else infer(smiles)
        vec = vec / np.linalg.norm(vec) * np.median(np.linalg.norm(model.dv.vectors, axis=1))
        gv = group_vecs() if group_mode == GROUP_DIFF else group_plain_vecs()
        # plain vectors arrive already scaled; difference vectors keep the 3x step
        scale = 3 if group_mode == GROUP_DIFF else 1
        deltas = {g: scale * gv[g] for g in groups if g in gv}
        skipped = [g for g in groups if g not in gv]
        if skipped:
            st.warning(
                f"No {group_mode} vector for {', '.join(skipped)}: with "
                f"{MODEL_TOKENS} tokens the group's own fragment has no "
                "representation in the vocabulary. Use the averaged difference "
                "for these." if group_mode == GROUP_PLAIN else
                f"No vector available for {', '.join(skipped)}.")
        for g, d in deltas.items():
            hits.append((g, *next((t, sim) for t, sim in model.dv.similar_by_vector(vec + d, topn=50) if t != smiles and Chem.MolFromSmiles(t))))

    cols = st.columns(1 + len(hits))
    with cols[0]:
        ref = show(smiles, "Starting molecule")
    for col, (g, tag, sim) in zip(cols[1:], hits):
        with col:
            show(tag, f"{g}: similarity {sim:.3f}", ref)

    if searched:
        cloud = solubility_cloud()
        if cloud is None:
            st.info("Solubility model unavailable, so the 3D plot is not drawn.")
        else:
            start = place(smiles)
            if start is None:                       # inferred vector, not a dataset tag
                mu, W = fit_pca()
                p = (vec - mu) @ W
                pred = predict_logS(smiles)
                start = {"PC1": float(p[0]), "PC2": float(p[1]),
                         "z": pred["logS"], "logS": pred["logS"]}
            mu, W = fit_pca()
            found = {g: (tag, sim) for g, tag, sim in hits}
            group_points = []
            for g, d in deltas.items():
                target = vec + d                     # the point the group vector aims at
                p = (target - mu) @ W
                shift = logS_shift(d)
                if shift is None:
                    continue
                tip = {"PC1": float(p[0]), "PC2": float(p[1]),
                       "z": start["z"] + shift, "shift": shift}
                tag, sim = found.get(g, (None, None))
                group_points.append((g, tip, place(tag) if tag else None, tag, sim))
            st.plotly_chart(scatter_3d(cloud, start, smiles, group_points),
                            use_container_width=True)
            st.caption(
                f"{len(cloud):,} dataset molecules, height and colour both the "
                f"model's predicted logS, so up is more soluble. PC1 and PC2 hold "
                f"~33% of the embedding variance and almost none of the solubility "
                f"signal (correlation "
                f"{np.corrcoef(cloud['PC1'], cloud[Z_LOGS])[0, 1]:+.2f} and "
                f"{np.corrcoef(cloud['PC2'], cloud[Z_LOGS])[0, 1]:+.2f}), which is why "
                f"solubility earns its own axis. A solid arrow runs from the "
                f"starting molecule to the point its {group_mode} vector aims at, "
                f"marked x. No molecule sits there, so its height is the "
                f"molecule's own predicted logS plus a linear estimate of the "
                f"shift (the fit tracks the model at "
                f"{logS_estimator()[3]:+.2f} and is the same shift for any "
                f"starting molecule). The dotted line reaches the nearest real "
                "molecule, which lies wherever the dataset happens to have one, "
                "at its own predicted logS. Drag to rotate.")

# --- Component 2: nearest molecule with a target property value ---

PROP_COLS = ["HBA", "HBD", "ROTB", "AROM"]

@st.cache_resource
def prop_groups():
    """For each property, map a value -> array of indices into model.dv.vectors."""
    pdf = pd.read_csv("data/zinc250k_qed_properties.csv", usecols=["smiles", *PROP_COLS])
    idx = pdf["smiles"].map(model.dv.key_to_index)
    pdf = pdf[idx.notna()].assign(_i=idx.dropna().astype(int))
    return {c: {int(v): g["_i"].to_numpy() for v, g in pdf.groupby(c)} for c in PROP_COLS}

def nearest_with_value(vec, prop, value, topn=1, exclude=None):
    """Top-n molecules with prop == value, ranked by cosine similarity to vec."""
    rows = prop_groups()[prop].get(int(value))
    if rows is None or not len(rows):
        return []
    V = model.dv.vectors[rows]
    sims = V @ vec / (np.linalg.norm(V, axis=1) * np.linalg.norm(vec) + 1e-12)
    out = []
    for j in np.argsort(-sims):
        tag = model.dv.index_to_key[rows[j]]
        if tag != exclude and Chem.MolFromSmiles(tag):
            out.append((tag, float(sims[j])))
            if len(out) == topn:
                break
    return out

st.divider()
st.header("Nearest molecules with a target property value")

target_smiles = st.text_input(
    "Starting SMILES string:", value=smiles,
    placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O", key="prop_smiles").strip()
prop = st.selectbox("Property", PROP_COLS, index=PROP_COLS.index("ROTB"))
values = sorted(prop_groups()[prop])
start_mol = Chem.MolFromSmiles(target_smiles) if target_smiles else None
if start_mol is not None:
    current = int(getattr(QED.properties(start_mol), prop))
    st.caption(f"Starting molecule: {prop} = {current}")
else:
    current = None
target_value = st.selectbox(
    f"Target {prop}", values,
    index=values.index(current) if current in values else 0,
    format_func=lambda v: f"{v}  ({len(prop_groups()[prop][v]):,} molecules)")
topn = st.slider("Number of candidates", 1, 10, 1, key="prop_topn")

if st.button("Find nearest", key="prop_find"):
    if start_mol is None:
        st.warning("Enter a valid SMILES string first.")
    else:
        vec = model.dv[target_smiles] if target_smiles in model.dv else infer(target_smiles)
        found = nearest_with_value(vec, prop, target_value, topn=topn, exclude=target_smiles)
        if not found:
            st.warning(f"No molecule found with {prop} = {target_value}.")
        else:
            cols = st.columns(1 + len(found))
            with cols[0]:
                ref = show(target_smiles, "Starting molecule")
            for col, (rank, (tag, sim)) in zip(cols[1:], enumerate(found, 1)):
                with col:
                    show(tag, f"#{rank} · {prop} = {target_value}: similarity {sim:.3f}", ref)
            if len(found) < topn:
                st.caption(f"Only {len(found)} molecule(s) available with {prop} = {target_value}.")
