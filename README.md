# Otoscopic Image Classifier

A deep learning model and a small local desktop app that classify otoscopic (eardrum) photos into five conditions and show the probability of each one.

This is the software part of my dissertation on computer-aided diagnosis in otology.

> **Research prototype, not a medical device.** The output is a computer suggestion for study purposes. It does not replace an examination by a doctor.

---

## What it does

- Takes one or many otoscopic photos (JPG, PNG, BMP, TIFF, WebP).
- Shows the most likely condition, its probability, and the ranking of all classes.
- Says **"not sure"** when the top probability is below a confidence threshold (0.60 by default, adjustable in the page).
- Lets you download all results as a CSV file.
- Runs fully on your computer (`127.0.0.1`). Photos are **not saved** and nothing is sent over the internet.

### Classes

| Class | Shown as |
|---|---|
| Acute_Otitis_Media | Acute Otitis Media |
| Cerumen_Impaction | Cerumen impaction and earwax plug |
| Chronic_Otitis_Media | Chronic Otitis Media |
| Myringosclerosis | Myringosclerosis |
| Normal | Normal |

---

## The model

| | |
|---|---|
| Architecture | MobileNetV2, fine-tuned (regularised fine-tuning) |
| Dataset version | five-class otoscopy dataset |
| Input | 224 × 224 RGB |
| Preprocessing | Resize → Gaussian blur (kernel 3, sigma 0.8) → ImageNet normalisation |
| Export format | TorchScript (`model.pt`), so no architecture code is needed to run it |

### Test results (754 test images)

| Metric | Value |
|---|---|
| Balanced accuracy | 0.898 |
| Macro F1 | 0.876 |
| Macro AUC | 0.969 |
| Macro precision | 0.873 |

### How the data was handled

The notebook is built to avoid data leakage:

1. Integrity check and image fingerprints (MD5).
2. Exact duplicates found with MD5.
3. Near-duplicates found with CNN embeddings and cosine similarity, then grouped.
4. One split, **stratified and grouped** (70% train / 15% validation / 15% test), so look-alike photos never end up in different sets.
5. Several networks compared on the single split, then with group-aware 5-fold cross-validation.
6. The chosen network is evaluated on the test set and exported for the software.

---

## Project structure

```
.
├── Otoscopic_Computer_Vision_v14.ipynb   data preparation, training, evaluation, export
├── webapp.py                             local web server and the page in the browser
├── predictor.py                          loads the model, same preprocessing as the notebook
├── parity_check.py                       checks that the software and the notebook agree
├── build_exe.bat                         builds OtoscopyPrototype.exe
└── export/
    ├── model.pt
    ├── model_config.json                 class names, image size, normalisation, threshold, metrics
    └── test_predictions.csv              the notebook's own test predictions
```

`predictor.py` has no user interface. The web app, the parity check and any future interface (for example a phone backend) all use the same `OtoPredictor` class, so they give the same answer for the same photo.

---

## Quick start

### 1. Export the model from the notebook

Run **Cell 8a** and then **Cell 8b** of `Otoscopic_Computer_Vision_v14.ipynb`. They create:

- `model.pt`
- `model_config.json`
- `test_predictions.csv`

Put these three files in a folder named `export`, next to `webapp.py`.

### 2. Install the requirements

```bash
pip install torch torchvision pillow numpy pandas
```

### 3. Run the app

```bash
python webapp.py
```

The browser opens by itself. The page shows "Loading" until the model is ready. The program quits when you close the tab or press **Quit program**.

### Use it without the interface

```bash
python predictor.py photo1.jpg photo2.png some_folder
```

---

## Check that the software matches the notebook

```bash
python parity_check.py          # all test images
python parity_check.py 100      # first 100 only, quicker
```

It prints how many images get the same predicted class as the notebook and the largest difference in any class probability. Very small probability differences are normal (the notebook ran on the GPU, this runs on the CPU). The predicted classes should be the same for practically every image.

---

## Build a Windows `.exe`

1. Find the path of your Python executable:

   ```bash
   python -c "import sys; print(sys.executable)"
   ```

2. Go to the project folder:

   ```bat
   cd /d C:\path\to\project
   ```

3. Build (it takes about 5–10 minutes):

   ```bat
   .\build_exe.bat "C:\path\to\project\.venv\Scripts\python.exe"
   ```

4. The program is in `dist\OtoscopyPrototype`. Double-click `OtoscopyPrototype.exe`.

To use it on another Windows computer, zip the whole `dist\OtoscopyPrototype` folder and unzip it there. Python is not needed on that computer. Windows may show "Windows protected your PC": click **More info**, then **Run anyway**.

When it runs as an `.exe` there is no console window, so messages are written to `%LOCALAPPDATA%\OtoscopyPrototype\log.txt`.

---

## Limitations

- Trained and tested on one dataset. Results on photos from other otoscopes, clinics or patient groups may be different.
- Only five classes. Any other ear condition will still be forced into one of them (the "not sure" threshold helps, but does not solve this).
- Phone photos are turned upright using their EXIF tag, but the training images were read without it.
- Not validated for clinical use.

---

## License and citation

Add your license here.

If you use this work, please cite the dissertation: *add title, author, university, year.*
