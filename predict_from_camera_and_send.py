import cv2
from PIL import Image
import torch
import torchvision.transforms as transforms

def predict_from_camera_and_send(model, CLASSES, IMG_SIZE, show_and_send_prediction):
    """Use laptop camera to predict flower type and send result."""
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print('Cannot open camera')
            return
        print('Press SPACE to capture and predict, or ESC to exit.')
        while True:
            ret, frame = cap.read()
            if not ret:
                print('Failed to grab frame')
                break
            cv2.imshow('Camera - Press SPACE to predict', frame)
            key = cv2.waitKey(1)
            if key % 256 == 27:  # ESC pressed
                print('Escape hit, closing...')
                break
            elif key % 256 == 32:  # SPACE pressed
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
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
                print(f'Predicted class: {prediction}')
                cv2.putText(frame, f'Prediction: {prediction}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                cv2.imshow('Camera - Prediction', frame)
                cv2.waitKey(2000)
                # Show and send prediction to phone/GUI
                try:
                    show_and_send_prediction(prediction)
                except Exception as e:
                    print(f'Could not send prediction: {e}')
        cap.release()
        cv2.destroyAllWindows()
    except Exception as e:
        print(f'Error in camera prediction: {e}')

# Example usage (in notebook or script):
# from predict_from_camera_and_send import predict_from_camera_and_send
# predict_from_camera_and_send(model, CLASSES, IMG_SIZE, show_and_send_prediction)
