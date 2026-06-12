# Face Detection and Recognition System

This repository contains a simple face recognition pipeline using OpenCV.

## Requirements

Install the Python dependencies:

```powershell
c:/Users/vgoku/OneDrive/Desktop/face_detection/.venv/Scripts/python.exe -m pip install -r requirements.txt
```

If you want to use Google AI Studio API key support in the project, set it via an environment variable instead of embedding the key directly in code:

```powershell
setx GOOGLE_AI_STUDIO_API_KEY "YOUR_KEY_HERE"
```

Restart PowerShell after setting the variable and keep the key private. Do not paste your API key into source files or chat.


## 1. Collect face dataset

Capture face samples for each subject using the camera.

```powershell
python collect_dataset.py --name Alice --count 60
```

This creates `dataset/Alice/` with preprocessed face images.

## 2. Train recognition model

Train an LBPH face recognizer on the collected data:

```powershell
python train_model.py --dataset-dir dataset --model-path models/face_recognizer.yml --labels-path models/labels.json
```

## 3. Detect and identify faces

Run live recognition from the camera:

```powershell
python recognize.py --camera 0
```

## 4. Verify a specific identity

Verify whether the detected face matches a claimed name:

```powershell
python recognize.py --camera 0 --verify-name Alice
```

## 5. Capture a probe photo and save it

Capture a probe image from the camera and save it without immediately recognizing:

```powershell
python recognize.py --camera 0 --capture-probe --save-path probe.jpg
```

The script will prompt you to press SPACE to capture the probe photo and save it to `probe.jpg`.

## 6. Verify by capturing a new face

Capture a new face from the camera and verify it immediately against the trained database:

```powershell
python recognize.py --camera 0 --verify-capture --save-path verify.jpg
```

This captures a verification image, saves it to `verify.jpg`, and then prints whether the face is recognized.

## 7. Compare the saved probe image with live camera

Compare the saved probe against the live camera feed. You can also delay the comparison for a few seconds:

```powershell
python recognize.py --camera 0 --compare-probe --save-path probe.jpg --wait-seconds 10
```

Or compare from an existing image file:

```powershell
python recognize.py --camera 0 --compare-probe --probe-image path\to\probe.jpg --wait-seconds 10
```

## 8. Directly compare two captured faces

Capture two faces and compare them directly without running the trained face recognizer. This is faster and avoids model-based recognition for a quick match.

```powershell
python recognize.py --camera 0 --direct-compare --direct-threshold 40
```

The script will ask you to capture the first face, then the second face, and will output a similarity percentage and match result.

## 9. Recognize from an image file

```powershell
python recognize.py --image path\to\test.jpg
```
