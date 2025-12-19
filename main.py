import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
from pathlib import Path

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================
class CustomCNN(nn.Module):
    def __init__(self, num_classes=5):
        super(CustomCNN, self).__init__()

        # Block 1: 128x128 -> 64x64
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 2: 64x64 -> 32x32
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 3: 32x32 -> 16x16
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 4: 16x16 -> 8x8
        self.layer4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Fully Connected Layers
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.fc_layers(x)
        return x


# ============================================================================
# CONFIGURATION & SETUP
# ============================================================================
IMAGE_SIZE = 128
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
NUM_CLASSES = 5

device = torch.device("cpu")

# Image transforms for inference
inference_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])


# ============================================================================
# MODEL LOADING
# ============================================================================
@st.cache_resource
def load_model(model_path="best_wbc_model.pt"):
    """Load the pre-trained model from checkpoint."""
    model = CustomCNN(num_classes=NUM_CLASSES).to(device)
    
    if Path(model_path).exists():
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint)
        model.eval()
        st.success("✓ Model loaded successfully!")
        return model
    else:
        st.error(f"❌ Model file not found: {model_path}")
        return None


# ============================================================================
# INFERENCE FUNCTION
# ============================================================================
def predict_image(model, image, device):
    """Perform classification on a single image."""
    # Transform and prepare image
    image_tensor = inference_transforms(image).unsqueeze(0).to(device)
    
    # Forward pass
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
    
    return predicted_class, confidence, probabilities[0].cpu().numpy()


# ============================================================================
# STREAMLIT APP
# ============================================================================
def main():
    # Page configuration
    st.set_page_config(
        page_title="WBC Classification",
        page_icon="🩸",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Title and description
    st.title("🩸 White Blood Cell Classification")
    st.markdown("""
    **Automatic classification of white blood cells using deep learning**
    
    Upload an image of a white blood cell to get an instant classification with confidence score.
    """)
    
    # Load model
    model = load_model("best_wbc_model.pt")
    
    if model is None:
        st.error("Unable to proceed. Model not found.")
        return
    
    # Create tabs for different sections
    tab1, tab2 = st.tabs(["📸 Classification", "ℹ️ About"])
    
    with tab1:
        # Create two columns
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Upload Image")
            uploaded_file = st.file_uploader(
                "Choose an image...",
                type=["jpg", "jpeg", "png", "bmp"],
                help="Supported formats: JPG, JPEG, PNG, BMP"
            )
        
        if uploaded_file is not None:
            # Load and display image
            image = Image.open(uploaded_file).convert("RGB")
            
            with col1:
                st.image(image, caption="Uploaded Image", width='stretch')
            
            # Perform classification
            with col2:
                st.subheader("Classification Results")
                
                with st.spinner("Analyzing image..."):
                    predicted_class, confidence, all_probs = predict_image(model, image, device)
                    class_name = CLASS_NAMES[predicted_class]
                
                # Display predicted class
                st.success(f"**Predicted Class:** {class_name}")
                st.metric(label="Confidence Score", value=f"{confidence*100:.2f}%")
                
                # Display all class probabilities
                st.subheader("Class Probabilities")
                prob_dict = {CLASS_NAMES[i]: f"{all_probs[i]*100:.2f}%" for i in range(NUM_CLASSES)}
                
                # Create a bar chart
                st.bar_chart(data={
                    CLASS_NAMES[i]: all_probs[i] * 100 for i in range(NUM_CLASSES)
                })
                
                # Display probabilities in a table
                st.write("**Detailed Probabilities:**")
                prob_data = {
                    "Class": CLASS_NAMES,
                    "Probability": [f"{p*100:.2f}%" for p in all_probs],
                    "Score": all_probs
                }
                st.dataframe(prob_data, hide_index=True)
        
        else:
            st.info("👆 Please upload an image to get started!")
    
    with tab2:
        st.subheader("About This Application")
        
        st.markdown("""
        ### Model Information
        - **Architecture:** Custom Convolutional Neural Network (CNN)
        - **Input Size:** 128x128 pixels
        - **Classes:** 5 types of white blood cells
        - **Model File:** best_wbc_model.pt
        
        ### Supported Cell Types
        1. **Basophil** - Immune cells with coarse granules
        2. **Eosinophil** - Cells with acidophilic granules
        3. **Lymphocyte** - Small immune cells
        4. **Monocyte** - Larger immune cells
        5. **Neutrophil** - Most abundant white blood cells
        
        ### How to Use
        1. Upload an image of a white blood cell
        2. Wait for the model to analyze the image
        3. View the classification result and confidence score
        4. Check the probability distribution across all classes
        
        ### Image Requirements
        - Format: JPG, JPEG, PNG, or BMP
        - The model works best with clear, well-focused images
        - Image will be automatically resized to 128x128 pixels
        
        ### Technical Details
        - **Framework:** PyTorch
        - **Interface:** Streamlit
        - **Device:** CPU/GPU (automatic detection)
        """)
        
        st.info("**Note:** This model is trained on the White Blood Cells dataset and may require similar image quality and conditions for optimal performance.")


if __name__ == "__main__":
    main()
