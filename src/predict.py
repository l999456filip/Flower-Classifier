import os
import torch
import torchvision.transforms as transforms
from PIL import Image
try:
    from src.train import FlowerCNN, CLASSES, IMG_SIZE, MODEL_PATH
except ModuleNotFoundError:
    # Fallback for direct script execution
    from train import FlowerCNN, CLASSES, IMG_SIZE, MODEL_PATH

def load_model():
    model = FlowerCNN(num_classes=len(CLASSES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    model.eval()
    return model

def predict(image_path):
    # Use the absolute Images directory as the root
    IMAGES_ROOT = r"D:\watashino\Final War\myproject2\uv\Images"
    # If the image_path is not absolute, join with IMAGES_ROOT
    if not os.path.isabs(image_path):
        image_path = os.path.join(IMAGES_ROOT, image_path)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0)
    model = load_model()
    with torch.no_grad():
        outputs = model(image)
        _, pred = torch.max(outputs, 1)
        return CLASSES[pred.item()]

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path_relative_to_Images_or_absolute>")
    else:
        try:
            result = predict(sys.argv[1])
            print(f"Predicted class: {result}")
        except FileNotFoundError as e:
            print(e)


#####python src/predict.py daisy/100080576_f52e8ee070_n.jpg

