# Project 5: Image Classifier with Transfer Learning

Tell apart 37 breeds of cats and dogs (Oxford-IIIT Pet, Parkhi, Vedaldi, Zisserman, Jawahar, 2012; licence CC BY-SA 4.0) with a pretrained EfficientNet B0. CPU only.

| Model (test, 3,669 photos) | top 1 | top 5 |
|---|---|---|
| Small network from scratch | 36.2% | 73.2% |
| Frozen features + logistic regression | 93.2% | 99.8% |
| Fine tuned last blocks | 92.4% | 99.3% |
| Frozen and tuned averaged | 93.8% | 99.8% |

Chance is 2.7%. Findings: frozen features match fine tuning within noise; forgetting the input scaling cost 15 points on 300 validation photos (80.0% vs 95.0%); answering only above 0.7 confidence gives 98.8% accuracy on 80.5% of photos; the main confusions are American pit bull vs Staffordshire bull terrier and Ragdoll vs Birman.

Files: `notebook.ipynb` (outputs saved), `script.py` (the same cells), `pets_model.py` (`predict`), `app.py` (Gradio page, written but not launched in the book). The first cell downloads the photos from Kaggle (`devdgohil/the-oxfordiiit-pet-dataset`) and the weights from the timm release; neither is stored here. `pets_model.py` needs `effnet_b0.pth`, `pets_tail.pt` and `pets_frozen.joblib`, which the notebook creates.
