# Deepfake Detection using Deep Learning

A deep learning pipeline that classifies face images as **REAL** or **FAKE**, and shows **gender** and **age group** alongside each prediction. Built with PyTorch (EfficientNet-B0, transfer learning) and deployed as a Streamlit app.

Guvi final project · Domain: Computer Vision & AI Safety

## Results

| Model | Task | Test result |
|---|---|---|
| EfficientNet-B0 (cropped) | REAL / FAKE | **Accuracy 100%, F1 1.00, AUC 1.00** (1,220 images) |
| Random Forest (17 image features) | REAL / FAKE baseline | 99.84% (validation) |
| EfficientNet-B0 | Gender (Female / Male) | 50.4% accuracy, AUC 0.53 |
| EfficientNet-B0 | Age group (4 groups) | 23.2% accuracy (chance is 25%) |

Project targets for REAL / FAKE (accuracy ≥ 90%, F1 ≥ 0.85, AUC ≥ 0.90) are all met.

## Dataset

`dataset.csv`: 6,557 image URLs with `label` (REAL / FAKE), `gender` and `age_group`.

- REAL images are real photos (Unsplash, pravatar, randomuser); FAKE images are generated cartoon avatars (DiceBear, Multiavatar).
- **Cleaning:** 268 real photos labelled FAKE were corrected to REAL, and 441 duplicate photos were removed → **6,116 clean images**.
- **Split:** stratified and group-aware 70 / 10 / 20 → train 4,285 · validation 611 · test 1,220. Identical images never cross sets.

## Pipeline

| Step | Notebook | What it does |
|---|---|---|
| 01 | `Step01_RawData_EDA` | Explore the raw data: classes, sources, gender, age |
| 02 | `Step02_Data_Cleaning_Preprocessing` | Download, fix labels, remove duplicates, resize to 224 × 224 |
| 03 | `Step03_Split_Baseline` | Group-aware split, 17 image features, Logistic Regression and Random Forest baselines |
| 04 | `Step04_CNN_Training` | Fine-tune EfficientNet-B0: experiment A (padded) vs B (padding cropped) |
| 05 | `Step05_Test_Evaluation` | Test metrics, confusion matrix, ROC, demographic analysis, save `deepfake_detector.pkl` |
| 06 | `Step06_Gender_Classification` | Gender model (two-phase fine-tuning), save `gender_classifier.pkl` |
| 07 | `Step07_Age_Classification` | Age-group model (two-phase fine-tuning), save `age_classifier.pkl` |
| 08 | `Step08_Streamlit_App` | Run the Streamlit app in Colab with a public link |

## Key findings

- **REAL vs FAKE is photo vs cartoon.** Even simple features reach 99.8%, so the CNN's 100% shows it separates photos from illustrations, not subtle deepfake artifacts.
- **Padding shortcut tested.** Step 02 padding appears on 88.7% of REAL photos and 0% of avatars. A model trained with the padding removed (experiment B) still scores 100%, so the CNN does not depend on it. Experiment B is the final model.
- **Gender and age labels are unreliable.** Of 397 duplicated photos, 262 have conflicting gender labels and 295 have conflicting age labels. On randomuser photos, whose gender labels come from the source, the gender model is 89.5% correct; on Unsplash labels it is at chance. The limit is the data, not the model.

## Streamlit app

Upload any face image to get REAL / FAKE, gender and age group, each with percentages.

- For an external FAKE image, gender and age show *Not applicable* (those models learned from real photos only).
- For a dataset avatar (file name ending in its image ID, e.g. `4008.jpg`), gender and age come from the dataset.

**Run on a laptop (CPU is enough):**

```
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

**Run in Colab:** open `notebooks/Step08_Streamlit_App.ipynb` and run the cells; it prints a public `trycloudflare.com` link.

## Repository structure

```
app.py                  Streamlit app
requirements.txt        Libraries for the app
dataset_clean.csv       Used by the app to recognise dataset images
models/                 deepfake_detector.pkl, gender_classifier.pkl, age_classifier.pkl
notebooks/              Step01 … Step08 notebooks, with outputs
data/                   dataset.csv, train / val / test splits, cleaning logs
```

Images are not stored in this repository: `dataset.csv` holds their URLs, and Step 02 downloads them.

## Limitations and future work

- A photorealistic AI-generated face may be called REAL, because the FAKE class contains only cartoon avatars. A harder dataset with real deepfakes (e.g. FaceForensics++) would test true deepfake detection.
- Gender and age need reliable labels; a labelled face dataset would make these models useful.
- Face detection and cropping before prediction would help with group photos and small faces.

## Tech stack

Python · PyTorch · torchvision · scikit-learn · OpenCV · pandas · Streamlit · Google Colab (T4 GPU)
