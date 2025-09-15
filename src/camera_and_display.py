import threading
import tkinter as tk
import cv2
from PIL import Image
import torch
import torchvision.transforms as transforms
import paho.mqtt.client as mqtt
import os
import sys
import torch.nn as nn

# --- MQTT Configuration ---
MQTT_BROKER = "10.157.189.190"
MQTT_PORT = 1883
MQTT_TOPIC = "phone/text"

# --- Model and Camera Setup ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model.pth')
CLASSES = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
IMG_SIZE = 128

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

# --- GUI Setup ---
root = tk.Tk()
root.title("Camera Flower Prediction & MQTT Display")
root.geometry("400x250")

main_frame = tk.Frame(root, padx=20, pady=20)
main_frame.pack(expand=True, fill="both")

status_label = tk.Label(main_frame, text="Connecting...", font=("Helvetica", 10), fg="orange")
status_label.pack(pady=(0, 10))

DEFAULT_LABEL = "In search of petaled beauty"
message_label = tk.Label(main_frame, text=DEFAULT_LABEL, font=("Helvetica", 20))
message_label.pack(pady=10, expand=True)

# --- MQTT Client Setup ---
client = mqtt.Client()

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("Connected to MQTT Broker!")
        status_label.config(text=f"Connected to {MQTT_BROKER}", fg="green")
    else:
        print(f"Failed to connect, return code {rc}\n")
        status_label.config(text=f"Failed to connect", fg="red")

client.on_connect = on_connect

try:
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
except Exception as e:
    status_label.config(text=f"Connection Error", fg="red")
    print(f"Could not connect to MQTT Broker: {e}")

client.loop_start()

# --- Camera Prediction Thread ---
def camera_predict_loop():
    try:
        if not os.path.exists(MODEL_PATH):
            print(f"Model file not found: {MODEL_PATH}")
            status_label.config(text="Model file not found", fg="red")
            root.after(0, lambda: message_label.config(text="Model file not found"))
            return
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = FlowerCNN(num_classes=len(CLASSES))
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print('Cannot open camera')
            status_label.config(text="Cannot open camera", fg="red")
            root.after(0, lambda: message_label.config(text="Cannot open camera"))
            return
        print('Press ESC in camera window to exit.')
        while True:
            ret, frame = cap.read()
            if not ret:
                print('Failed to grab frame')
                root.after(0, lambda: message_label.config(text="Failed to grab frame"))
                break
            h, w, _ = frame.shape
            roi_size = min(h, w) // 2
            x1 = w // 2 - roi_size // 2
            y1 = h // 2 - roi_size // 2
            x2 = x1 + roi_size
            y2 = y1 + roi_size
            roi = frame[y1:y2, x1:x2]
            img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img)
            transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            input_tensor = transform(pil_img).unsqueeze(0).to(device)
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.softmax(outputs, dim=1)
                conf, pred = torch.max(probs, 1)
                prediction = CLASSES[pred.item()]
                confidence = conf.item()
            print(f"Predicted: {prediction} (confidence: {confidence:.2f})")  # Debug print
            # Show prediction only if confidence is above threshold
            CONFIDENCE_THRESHOLD = 0.7
            if confidence >= CONFIDENCE_THRESHOLD:
                root.after(0, lambda p=prediction: message_label.config(text=p))
            else:
                root.after(0, lambda: message_label.config(text=DEFAULT_LABEL))
            # Publish to phone/text
            client.publish(MQTT_TOPIC, prediction, retain=True)
            # Draw rectangle and label on camera window
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f'{prediction}' if confidence >= CONFIDENCE_THRESHOLD else DEFAULT_LABEL
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
            label_x = x1 + 5
            label_y = y1 + label_size[1] + 10
            cv2.rectangle(frame, (label_x - 2, label_y - label_size[1] - 5), (label_x + label_size[0] + 2, label_y + 5), (0,255,0), cv2.FILLED)
            cv2.putText(frame, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
            cv2.imshow('Camera - Flower Prediction', frame)
            key = cv2.waitKey(1)
            if key % 256 == 27:  # ESC pressed
                print('Escape hit, closing...')
                break
        cap.release()
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"Error in camera prediction loop: {e}")
        root.after(0, lambda: message_label.config(text=f"Error: {e}"))

# Start camera prediction in a background thread
threading.Thread(target=camera_predict_loop, daemon=True).start()

# Start the GUI main loop
root.mainloop()

client.loop_stop()
