# Otoscopy prototype (software part of the dissertation)

A small local web app. It takes otoscopic photos and shows the most likely condition with its probability.
It uses the network trained in the notebook. It is a research prototype, not a medical device.
It runs on this computer only (127.0.0.1) and does not save the photos.

## Folder

    software/
      webapp.py             the program: local web server and the page in the browser
      predictor.py          loads the model, same preprocessing as the notebook
      parity_check.py       checks that software and notebook give the same answers
      build_exe.bat         builds OtoscopyPrototype.exe with the help of some commands
      export/               model.pt, model_config.json, test_predictions.csv  (written by Cell 8b)


## Run it

1. In the notebook run Cell 8a, then Cell 8b (Otoscopic_Computer_Vision_v14.ipynb)
2. It creates 3 files ( model.pt / model_config.json / test_predictions.csv)
3. We put these 3 files inside a folder named export in the same folder with our web application.


Our Web Application has 3 files also (parity_check.py / predictor.py / webapp.py )

## Make the .exe

1. How to find the path of the executable file inside python, we run inside our terminal
    python -c "import sys; print(sys.executable)"  

2. Then we go to the folder with cd /d C:\Users\agkap\Desktop\Disseration\Software_build (in our case)

3. We Build the .exe file with the following command
   .\build_exe.bat "C:\Users\agkap\Desktop\Disseration\Software_build\.venv\Scripts\python.exe"

   We wait 5-10 minutes.........

2. The program is in dist\OtoscopyPrototype. Double-click OtoscopyPrototype.exe.
3. To use it on another Windows computer, zip the whole dist\OtoscopyPrototype folder and unzip it there.
   Python is not needed on that computer. Windows may show "Windows protected your PC": click More info, then Run anyway.


