import os
import torch
import rasterio
import numpy as np
import segmentation_models_pytorch as smp
from flask import Flask, request, render_template_string
from PIL import Image

# --- 1. Initialization ---
app = Flask(__name__)

# Define paths and create folders if they don't exist
UPLOAD_FOLDER = 'uploads'
STATIC_FOLDER = 'static'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['STATIC_FOLDER'] = STATIC_FOLDER

# Set the device to GPU if available, otherwise CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- 2. Load the Trained PyTorch Model ---
# The model architecture must be identical to the one used for training
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None, # We load our own weights, not ImageNet's
    in_channels=12,
    classes=1,
)

# Load your trained model weights (.pth file)
MODEL_PATH = 'final_pretrained_water_segmentation_model.pth'
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device(DEVICE)))
model.to(DEVICE)
model.eval() # IMPORTANT: Set the model to evaluation mode
print("✅ PyTorch Model loaded and ready.")


# --- 3. Define Helper Functions ---
def preprocess_image(file_path):
    """Loads a 12-band .tif image and prepares it for the model."""
    with rasterio.open(file_path) as src:
        image = src.read() # Reads into a (Channels, Height, Width) numpy array
    image_tensor = torch.from_numpy(image).float().unsqueeze(0) # Add batch dimension -> (1, C, H, W)
    return image_tensor

def save_output_mask(mask_tensor, output_filename):
    """Saves the model's output tensor as a displayable PNG image."""
    # Apply sigmoid and a 0.5 threshold to get a binary mask
    mask = torch.sigmoid(mask_tensor).squeeze().cpu().detach().numpy()
    binary_mask = (mask > 0.5).astype(np.uint8) * 255 # Convert boolean mask to 0-255 image

    # Save the mask image using Pillow
    img = Image.fromarray(binary_mask)
    output_path = os.path.join(app.config['STATIC_FOLDER'], output_filename)
    img.save(output_path)
    return output_filename


# --- 4. Define Flask Routes (Web Pages) ---
@app.route('/', methods=['GET', 'POST'])
def upload_and_predict():
    if request.method == 'POST':
        # Check if a file was included in the request
        if 'file' not in request.files:
            return "No file part in the request."
        file = request.files['file']
        if file.filename == '':
            return "No file selected."

        if file:
            # Save the uploaded file to the 'uploads' folder
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)

            # Process the image and get a prediction from the model
            input_tensor = preprocess_image(filepath)
            with torch.no_grad():
                output = model(input_tensor.to(DEVICE))
            
            # Save the output mask to the 'static' folder
            output_filename = "mask_" + os.path.basename(file.filename) + ".png"
            saved_mask_path = save_output_mask(output, output_filename)

            # Render the page again, but this time with the result image
            return render_template_string(HTML_TEMPLATE, result=True, mask_image=saved_mask_path)

    # For a GET request, just display the initial upload form
    return render_template_string(HTML_TEMPLATE, result=False)

# --- 5. Simple HTML Template ---
# For a bigger project, you would save this in a separate 'templates/index.html' file
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Water Segmentation Service</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; margin: 2em; background-color: #f4f4f9; color: #333; }
        h1, h2 { text-align: center; color: #0056b3; }
        .container { max-width: 700px; margin: auto; padding: 2em; background: #fff; border: 1px solid #ddd; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        form { display: flex; flex-direction: column; align-items: center; gap: 1em; }
        input[type="file"] { border: 1px solid #ccc; padding: 0.5em; border-radius: 4px; }
        input[type="submit"] { padding: 0.7em 1.5em; background-color: #007bff; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 1em; }
        input[type="submit"]:hover { background-color: #0056b3; }
        .result { text-align: center; margin-top: 2em; }
        img { max-width: 100%; border: 1px solid #ddd; border-radius: 4px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Water Segmentation from Satellite Imagery</h1>
        <form method="post" enctype="multipart/form-data">
            <p>Upload a 12-band GeoTIFF (.tif) file to get the water mask:</p>
            <input type="file" name="file" required>
            <input type="submit" value="Predict">
        </form>

        {% if result %}
        <div class="result">
            <h2>Prediction Result:</h2>
            <img src="{{ url_for('static', filename=mask_image) }}" alt="Segmentation Mask">
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

# --- 6. Run the Application ---
if __name__ == '__main__':
    # The app will run on http://127.0.0.1:5000
    app.run(debug=True)