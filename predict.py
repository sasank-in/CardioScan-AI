import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import torch.nn as nn

# Class names
class_names = ['cardiomegaly', 'normal']

# Transforms
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

transformer = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD)
])

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 🔧 Build SAME architecture as training
model = models.resnet50(weights=None)
num_ftrs = model.fc.in_features

model.fc = nn.Sequential(
    nn.Linear(num_ftrs, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, len(class_names))
)

# Load weights
state_dict = torch.load('resnet50_cardiomegaly.pth', map_location=device)
model.load_state_dict(state_dict)

model = model.to(device)
model.eval()
print("Model loaded successfully")

# Image path
image_path = 'sample-img.jpg'

try:
    image = Image.open(image_path).convert('RGB')
    print(f"Image loaded from: {image_path}")

    input_tensor = transformer(image)
    input_batch = input_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_batch)
        probs = torch.softmax(output, dim=1)[0]

    pred_idx = torch.argmax(probs).item()
    predicted_class = class_names[pred_idx]
    confidence = probs[pred_idx].item() * 100

    print(f"Predicted Class: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%")

except FileNotFoundError:
    print(f"Error: Image file not found at {image_path}")
except Exception as e:
    print(f"Error: {e}")
