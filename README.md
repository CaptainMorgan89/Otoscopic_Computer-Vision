Otoscopic Image Classifier

A deep learning model and a small local desktop app that classify otoscopic (eardrum) photos into five conditions and show the probability of each one.

This is the software part of my dissertation on computer-aided diagnosis in otology.

Research prototype, not a medical device. The output is a computer suggestion for study purposes. It does not replace an examination by a doctor.

What it does
Takes one or many otoscopic photos (JPG, PNG, BMP, TIFF, WebP).
Shows the most likely condition, its probability, and the ranking of all classes.
Says "not sure" when the top probability is below a confidence threshold (0.60 by default, adjustable in the page).
Lets you download all results as a CSV file.
Runs fully on your computer (127.0.0.1). Photos are not saved and nothing is sent over the internet.
Classes
Class	Shown as
Acute_Otitis_Media	Acute Otitis Media
Cerumen_Impaction	Cerumen impaction and earwax plug
Chronic_Otitis_Media	Chronic Otitis Media
Myringosclerosis	Myringosclerosis
Normal	Normal
The model
	
Architecture	MobileNetV2, fine-tuned (regularised fine-tuning)
Dataset version	five-class otoscopy dataset
Input	224 × 224 RGB
Preprocessing	Resize → Gaussian blur (kernel 3, sigma 0.8) → ImageNet normalisation
Export format	TorchScript (model.pt), so no architecture code is needed to run it
Test results (754 test images)
Metric	Value
Balanced accuracy	0.898
Macro F1	0.876
Macro AUC	0.969
Macro precision	0.873
How the data was handled

The notebook is built to avoid data leakage:

Integrity check and image fingerprints (MD5).
Exact duplicates found with MD5.
Near-duplicates found with CNN embeddings and cosine similarity, then grouped.
One split, stratified and grouped (70% train / 15% validation / 15% test), so look-alike photos never end up in different sets.
Several networks compared on the single split, then with group-aware 5-fold cross-validation.
The chosen network is evaluated on the test set and exported for the software.
