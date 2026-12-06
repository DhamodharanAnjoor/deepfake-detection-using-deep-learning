# Step 08 — Streamlit app: Deepfake Detection using Deep Learning
# Upload a face image -> REAL / FAKE, gender and age group, each with percentages.

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

MODEL_DIR  = Path(__file__).parent / "models"
DATA_FILE  = Path(__file__).parent / "dataset_clean.csv"      # to recognise internal images
AGE_GROUPS = ["18-25", "26-35", "36-50", "50+"]


@st.cache_resource
def load_bundle(name):
    with open(MODEL_DIR / name, "rb") as f:
        bundle = pickle.load(f)
    bundle["model"] = bundle["model"].to("cpu").eval()
    return bundle


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_FILE).set_index("image_id") if DATA_FILE.is_file() else None


def internal_row(filename):
    """Internal image = file name ends with the dataset image_id, e.g. 4008.jpg or ..._id4008.jpg"""
    match = re.search(r"(?:^|id)(\d+)\.(?:jpg|jpeg|png|webp)$", filename.lower())
    data = load_dataset()
    if match and data is not None and int(match.group(1)) in data.index:
        return data.loc[int(match.group(1))]
    return None


def prepare(bundle, image):
    """Same preparation as the notebooks: centre square, or edge padding for a padded model."""
    image = image.convert("RGB")
    w, h = image.size
    if bundle.get("remove_padding", True):
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        return image.crop((left, top, left + side, top + side))
    size = bundle["image_size"]
    scale = size / max(w, h)
    image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))))
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    top, left = (size - h) // 2, (size - w) // 2
    rgb = np.pad(rgb, ((top, size - h - top), (left, size - w - left), (0, 0)), mode="edge")
    return Image.fromarray(rgb)


@torch.no_grad()
def probabilities(bundle, image):
    transform = transforms.Compose([
        transforms.Resize((bundle["image_size"], bundle["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(bundle["normalize_mean"], bundle["normalize_std"]),
    ])
    x = transform(prepare(bundle, image)).unsqueeze(0)
    return torch.softmax(bundle["model"](x).float(), dim=1)[0].numpy()


def predict_all(image):
    fake_model, gender_model, age_model = (load_bundle(n) for n in
        ["deepfake_detector.pkl", "gender_classifier.pkl", "age_classifier.pkl"])

    p = probabilities(fake_model, image)
    p_fake = float(p[fake_model["class_to_index"]["FAKE"]])

    p = probabilities(gender_model, image)
    p_male = float(p[gender_model["class_to_index"]["Male"]])

    p = probabilities(age_model, image)
    groups = age_model.get("age_groups", AGE_GROUPS)
    p_age = {g: float(p[i]) for i, g in enumerate(groups)}

    return {
        "label" : "FAKE" if p_fake >= fake_model.get("threshold", 0.5) else "REAL",
        "p_real": 1 - p_fake, "p_fake": p_fake,
        "gender": "Male" if p_male >= 0.5 else "Female",
        "p_male": p_male, "p_female": 1 - p_male,
        "age"   : max(p_age, key=p_age.get),
        "p_age" : p_age,
    }


# ---------------- Page ----------------
st.set_page_config(page_title="Deepfake Detection", page_icon="🔍", layout="centered")
st.title("🔍 Deepfake Detection using Deep Learning")
st.write("Upload a face image (from the dataset or from anywhere). "
         "The app predicts **REAL / FAKE**, **gender** and **age group**.")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    row = internal_row(uploaded.name)
    left, right = st.columns([1, 1.2])
    left.image(image, caption=uploaded.name, width="stretch")
    if row is not None:
        left.caption(f"Internal image (dataset id {row.name}): label {row['label']}, "
                     f"gender {row['gender']}, age {row['age_group']}")
    else:
        left.caption("External image")

    with st.spinner("Predicting ..."):
        out = predict_all(image)
    show_model = out["label"] == "REAL"       # gender / age models are trained on real photos only

    with right:
        st.subheader("1. REAL or FAKE")
        conf = out["p_fake"] if out["label"] == "FAKE" else out["p_real"]
        (st.error if out["label"] == "FAKE" else st.success)(f"**{out['label']}**  ({conf:.1%})")
        st.write(f"REAL: {out['p_real']:.1%}  |  FAKE: {out['p_fake']:.1%}")

        st.subheader("2. Gender")
        if show_model:
            st.info(f"**{out['gender']}**  ({max(out['p_male'], out['p_female']):.1%})")
            st.write(f"Male: {out['p_male']:.1%}  |  Female: {out['p_female']:.1%}")
        elif row is not None:
            st.info(f"**{row['gender']}**  (from dataset)")
        else:
            st.warning("Not applicable (FAKE image)")

        st.subheader("3. Age group")
        if show_model:
            st.info(f"**{out['age']}**  ({out['p_age'][out['age']]:.1%})")
        elif row is not None:
            st.info(f"**{row['age_group']}**  (from dataset)")
        else:
            st.warning("Not applicable (FAKE image)")

    if show_model:
        st.write("**Age group percentages**")
        st.bar_chart(pd.Series(out["p_age"], name="probability"))
        st.dataframe(pd.DataFrame({"Age group": list(out["p_age"]),
                                   "Percentage": [f"{v:.1%}" for v in out["p_age"].values()]}),
                     hide_index=True)

    st.caption("Note: the REAL/FAKE model scores 100% on the test set. Gender and age models are "
               "trained on the dataset.csv labels, which are unreliable, so treat them as indicative only.")
