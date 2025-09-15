# UV Flower Classifier: Project and Code Description

## Project Overview

This project is a robust flower classification system using deep learning (PyTorch), with a full workflow in both Jupyter notebooks and standalone Python scripts. It classifies images of five flower types (daisy, dandelion, rose, sunflower, tulip) and integrates with MQTT to send predictions to your phone. It supports live camera prediction, GUI display, and persistent environment management using `uv`.

---

## Project Structure

- `Images/`: Contains subfolders for each flower class with images.
- `uv/`
  - `src/`
    - `train.py`: Model training and evaluation.
    - `predict.py`: Predicts flower type from an image.
    - `predict_from_camera.py`: Uses your laptop camera for live prediction and sends results via MQTT.
    - `display_prediction.py`: GUI that subscribes to MQTT and displays predictions.
    - `camera_and_display.py`: Merged script for live camera prediction, GUI display, and MQTT publishing.
  - `notebooks/`: Jupyter notebooks for the full workflow.
  - `model.pth`: Saved trained model.
  - `requirements.txt` & `pyproject.toml`: All dependencies for reproducible environments.

---

## Code Explanations

### 1. `train.py`
- Loads and preprocesses images from `Images/` using `torchvision`.
- Defines a simple CNN (`FlowerCNN`) for classification.
- Trains the model and saves it as `model.pth`.
- Evaluates the model and prints a classification report.

### 2. `predict.py`
- Loads the trained model.
- Preprocesses a given image and predicts its class.
- Can be run as a script: `python src/predict.py <image_path>`.

### 3. `predict_from_camera.py`
- Loads the trained model.
- Opens the laptop camera, extracts a central region of interest, and predicts the flower type in real time.
- Publishes the prediction and the count of processed images to MQTT topics for phone notification.
- Shows the prediction on the camera window.
- Can be run as a script.

### 4. `display_prediction.py`
- Simple Tkinter GUI.
- Subscribes to the MQTT topic and displays the latest prediction received from the camera script.

### 5. `camera_and_display.py`
- Combines live camera prediction, GUI display, and MQTT publishing in one script.
- Runs camera prediction in a background thread.
- Updates the GUI with the latest prediction and sends it to the phone via MQTT.

---

## Jupyter Notebooks

- Contain all steps: data loading, training, evaluation, prediction, live camera prediction, and MQTT integration.
- Include code cells for installing missing libraries, checking the Python environment, and robust error handling.

---

## Environment & Dependency Management

- All dependencies are listed in `requirements.txt` and `pyproject.toml`.
- Use `uv pip install -r requirements.txt` to install everything in your environment.
- The environment is persistent; you should not need to reinstall packages after VS Code restarts if you use the correct kernel.

---

## MQTT Integration

- Predictions are published to topics like `phone/text` and `flower/prediction`.
- Use an MQTT client app (e.g., IoT MQTT Panel) on your phone to subscribe to these topics and receive predictions.

---

## How to Use

1. **Install dependencies:**  
   `uv pip install -r requirements.txt`
2. **Train the model:**  
   `python src/train.py`
3. **Predict from an image:**  
   `python src/predict.py <image_path>`
4. **Live camera prediction and phone notification:**  
   `python src/predict_from_camera.py`
5. **GUI display of predictions:**  
   `python src/display_prediction.py`
6. **All-in-one camera, GUI, and MQTT:**  
   `python src/camera_and_display.py`
7. **Jupyter notebook:**  
   Open the notebook and run all cells for a full workflow.

---

If you need a more detailed explanation of any specific file or function, see the code comments or ask for further details.


## This project prepared by:
Aala'a Ibrahim
AC.NO. 202270104