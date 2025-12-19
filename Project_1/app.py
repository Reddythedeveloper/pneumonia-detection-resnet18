import gradio as gr
import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn
import cv2
import numpy as np
import torch.nn.functional as F

# --- 1. Device & Model Setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}")

# Re-create the model architecture
model = models.resnet18(weights=None)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2) # 2 classes: Normal, Pneumonia

# Load the saved weights
model.load_state_dict(torch.load('C:\\Projects\\Project_1\\pneumonia_resnet18_blackwell.pth', map_location=device))
model.to(device)
model.eval() # Set to evaluation mode is CRITICAL for inference

# --- 2. Define Transforms ---
# Must match the validation transforms from training
inference_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- 3. Grad-CAM Function ---
def get_gradcam(model, img_tensor, target_class):
    # Target the last convolutional layer of ResNet18
    target_layer = model.layer4[-1]
    
    gradients = []
    activations = []

    def save_gradient(grad): gradients.append(grad)
    def save_activation(act): activations.append(act)

    # Register hooks
    handle_g = target_layer.register_full_backward_hook(lambda module, grad_input, grad_output: save_gradient(grad_output[0]))
    handle_a = target_layer.register_forward_hook(lambda module, input, output: save_activation(output))

    # Forward pass
    output = model(img_tensor)
    
    # Zero grads, then backward pass for the target class
    model.zero_grad()
    target = output[:, target_class]
    target.backward()

    # Get gradients and activations
    grads = gradients[0].cpu().data.numpy()[0]
    acts = activations[0].cpu().data.numpy()[0]
    
    # Calculate weights by averaging gradients across spatial dimensions
    weights = np.mean(grads, axis=(1, 2))

    # Create the heatmap
    cam = np.zeros(acts.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * acts[i]

    # Apply ReLU and normalize
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8) # Add epsilon to avoid div by zero
    
    # Clean up hooks
    handle_g.remove()
    handle_a.remove()
    
    return cam

# --- 4. Main Prediction Function for Gradio ---
def predict_with_gradcam(input_img):
    # Convert Gradio image to RGB PIL Image
    img_pil = Image.fromarray(input_img.astype('uint8'), 'RGB')
    
    # Preprocess for the model
    img_tensor = inference_transforms(img_pil).unsqueeze(0).to(device)
    
    # --- Prediction ---
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = F.softmax(outputs, dim=1)
        conf, preds = torch.max(probabilities, 1)
    
    pred_idx = preds.item()
    class_names = ['Normal', 'Pneumonia']
    result_label = class_names[pred_idx]
    confidence_score = conf.item() * 100
    
    # --- Grad-CAM Visualization ---
    # We must enable grads for Grad-CAM to work
    with torch.set_grad_enabled(True):
        heatmap = get_gradcam(model, img_tensor, pred_idx)

    # Process original image for overlay
    original_img_np = np.array(img_pil.resize((224, 224)))
    original_img_np = cv2.cvtColor(original_img_np, cv2.COLOR_RGB2BGR)

    # Process heatmap for overlay
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # Create final overlay
    overlayed_img = cv2.addWeighted(original_img_np, 0.6, heatmap_color, 0.4, 0)
    overlayed_img = cv2.cvtColor(overlayed_img, cv2.COLOR_BGR2RGB)

    # Format output string
    output_str = f"Prediction: {result_label}\nConfidence: {confidence_score:.2f}%"
    
    return output_str, overlayed_img

# --- 5. Launch Gradio Interface ---
demo = gr.Interface(
    fn=predict_with_gradcam,
    inputs=gr.Image(label="Upload Chest X-Ray"),
    outputs=[
        gr.Textbox(label="Model Prediction"),
        gr.Image(label="Grad-CAM Heatmap (AI Focus)")
    ],
    title="Blackwell-Powered Pneumonia Detection AI",
    description="Upload a chest X-ray to see the model's prediction and a Grad-CAM heatmap highlighting the areas most critical to its decision. Powered by ResNet18 on NVIDIA RTX 5060."
)

if __name__ == "__main__":
    demo.launch()