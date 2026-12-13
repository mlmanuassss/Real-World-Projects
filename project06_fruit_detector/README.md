# Project 6: Fruit Detector for Your Own Objects

Find and name fruit in photos with a YOLO11n detector, trained on CPU. Data: Kaggle `afsananadia/fruits-images-dataset-object-detection` (public domain), 400 photos, 10 fruits, one labelled box per test photo. The first cell downloads it. The Ultralytics library is AGPL 3.0 (paid licence for commercial use).

| Model (80 test photos) | mAP50 | mAP50-95 |
|---|---|---|
| COCO detector, no training (knows 3 of 10 fruits) | at most 8% of photos | |
| YOLO11n from random weights, 260 photos, 40 epochs | 0.114 | 0.062 |
| YOLO11n from COCO weights, same training | 0.329 | 0.214 |

Findings: pretraining triples the score; the most confident box is right in name and box for 27.5% of photos (95% range 17.5 to 37.5%); the labels mark one fruit among many, so correct extra boxes count as mistakes; two fruits side by side are both found in 9% of glued photos. The notebook has the code and saved outputs. The model weights are not stored.
