import cv2
from PIL import Image
import torch
import torchvision.transforms as transforms

def predict_from_camera(model, CLASSES, IMG_SIZE):
    """Use laptop camera to predict flower type."""
    try:
        import paho.mqtt.client as mqtt
        mqtt_broker = "10.157.189.190"  # Update if needed
        mqtt_port = 1883
        topic_prediction = "flower/prediction"
        topic_count = "flower/prediction_count"
        topic_phone_text = "phone/text"  # Topic for phone display
        client = mqtt.Client()
        print(f"Connecting to MQTT broker at {mqtt_broker}:{mqtt_port} ...")
        client.connect(mqtt_broker, mqtt_port, 60)
        print("Connected to MQTT broker.")
        count = 0
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print('Cannot open camera')
            return
        print('Press ESC to exit.')
        while True:
            ret, frame = cap.read()
            if not ret:
                print('Failed to grab frame')
                break
            # Define a central square ROI
            h, w, _ = frame.shape
            roi_size = min(h, w) // 2
            x1 = w // 2 - roi_size // 2
            y1 = h // 2 - roi_size // 2
            x2 = x1 + roi_size
            y2 = y1 + roi_size
            roi = frame[y1:y2, x1:x2]
            # Preprocess ROI for prediction
            img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img)
            transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            input_tensor = transform(pil_img).unsqueeze(0)
            model.eval()
            with torch.no_grad():
                outputs = model(input_tensor)
                _, pred = torch.max(outputs, 1)
                prediction = CLASSES[pred.item()]
            # Draw rectangle and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f'{prediction}'
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
            label_x = x1 + 5
            label_y = y1 + label_size[1] + 10
            cv2.rectangle(frame, (label_x - 2, label_y - label_size[1] - 5), (label_x + label_size[0] + 2, label_y + 5), (0,255,0), cv2.FILLED)
            cv2.putText(frame, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
            cv2.imshow('Camera - Flower Prediction', frame)
            # --- Publish prediction and count ---
            result1 = client.publish(topic_prediction, prediction, retain=True)
            count += 1
            result2 = client.publish(topic_count, str(count), retain=True)
            # Also send the prediction as a text message to the phone
            result3 = client.publish(topic_phone_text, prediction, retain=True)
            print(f"Published prediction: {prediction} (result: {result1.rc}) | Count: {count} (result: {result2.rc}) | To phone: {prediction} (result: {result3.rc})")
            key = cv2.waitKey(1)
            if key % 256 == 27:  # ESC pressed
                print('Escape hit, closing...')
                break
        cap.release()
        cv2.destroyAllWindows()
    except Exception as e:
        print(f'Error in camera prediction: {e}')


# Standalone usage: load model and run prediction from camera
if __name__ == "__main__":
    import os
    import sys
    import torch.nn as nn

    # Set these according to your training
    MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model.pth')
    CLASSES = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
    IMG_SIZE = 128


    # Model definition copied from train.py
    class FlowerCNN(nn.Module):
        def __init__(self, num_classes):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * (IMG_SIZE // 8) * (IMG_SIZE // 8), 256), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(256, num_classes)
            )
        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x

    if not os.path.exists(MODEL_PATH):
        print(f"Model file not found: {MODEL_PATH}")
        sys.exit(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FlowerCNN(num_classes=len(CLASSES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    predict_from_camera(model, CLASSES, IMG_SIZE)


#### important commands
    ### cd uv
    ###  .\.venv\Scripts\python.exe src/predict_from_camera.py
