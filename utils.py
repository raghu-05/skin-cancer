import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from PIL import Image
import tensorflow.keras.backend as K

# --- Configuration ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model/skin_cancer_best_model_v5.keras')
IMG_SIZE = 260  # Must match the IMG_SIZE from your notebook

# --- Class Definitions ---
# These must be in the exact order your LabelEncoder used
CLASS_NAMES_SHORT = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

CLASS_DETAILS = {
    'akiec': {
        'full_name': 'Actinic Keratoses',
        'description': 'Often small, rough, or scaly patches on sun-exposed skin. They are pre-cancerous and should be monitored.'
    },
    'bcc': {
        'full_name': 'Basal Cell Carcinoma',
        'description': 'A type of skin cancer that most often develops on areas of skin exposed to the sun. Typically appears as a slightly shiny bump or pinkish patch.'
    },
    'bkl': {
        'full_name': 'Benign Keratosis-like Lesions',
        'description': 'Common, non-cancerous skin growths. They often appear as brown, black, or light tan growths that look waxy, scaly, or slightly raised.'
    },
    'df': {
        'full_name': 'Dermatofibroma',
        'description': 'Small, non-cancerous (benign) bumps that grow in the skin. They are firm and often reddish-brown.'
    },
    'mel': {
        'full_name': 'Melanoma',
        'description': 'A serious form of skin cancer. It is crucial to detect and treat it early. Often identified by changes in a mole\'s size, shape, color, or elevation (the ABCDEs).'
    },
    'nv': {
        'full_name': 'Melanocytic Nevi',
        'description': 'Commonly known as moles. These are typically benign (non-cancerous) clusters of pigmented cells that appear as small, dark brown spots.'
    },
    'vasc': {
        'full_name': 'Vascular Lesions',
        'description': 'Lesions composed of blood vessels, often appearing as red or purple spots (e.g., cherry angiomas). They are usually benign.'
    }
}


# --- Custom Focal Loss Function (from your notebook) ---
# This is required to load the model you trained.

# These weights are from your notebook's output (Cell 4)
class_weights = {
    0: 4.368593238822246, 1: 2.7848453249913105, 2: 1.3021290427433772,
    3: 12.440993788819876, 4: 1.2860353130016051, 5: 0.21338020666879728,
    6: 10.040100250626567
}
weights = [class_weights[i] for i in sorted(class_weights.keys())]
class_weights_tensor = tf.convert_to_tensor(weights, dtype=tf.float32)

def get_focal_loss(gamma=2.0):
    """
    Returns a focal loss function that incorporates class weights.
    'class_weights_tensor' must be defined in the global scope.
    """
    def focal_loss(y_true, y_pred):
        # Clip the prediction value
        epsilon = K.epsilon()
        y_pred = K.clip(y_pred, epsilon, 1. - epsilon)

        # Apply class weights to y_true
        y_true_weighted = y_true * class_weights_tensor

        # Calculate focal loss
        cross_entropy = -y_true_weighted * K.log(y_pred)
        focal_loss_val = K.pow(1. - y_pred, gamma) * cross_entropy

        # Sum over classes and take the mean over the batch
        return K.mean(K.sum(focal_loss_val, axis=1))

    return focal_loss

# --- Model Loading ---
# We load the model with the custom loss function
try:
    model = load_model(MODEL_PATH, custom_objects={'focal_loss': get_focal_loss()})
    print(f"Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# --- Prediction Functions ---
def process_image(image_path):
    """
    Loads and preprocesses an image for the model.
    """
    # Load image, convert to RGB (handles PNGs), and resize
    img = Image.open(image_path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    
    # Convert to numpy array and add batch dimension
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Model expects float32
    return img_array.astype('float32')

def predict_lesion(image_path):
    """
    Predicts the lesion type from an image path.
    """
    if model is None:
        raise Exception("Model is not loaded. Check model path and custom objects.")
        
    try:
        # Process the image
        img_array = process_image(image_path)
        
        # Get predictions (your model already has the preprocess_input layer)
        predictions = model.predict(img_array)
        
        # Get the top prediction
        predicted_index = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        # Map to class names
        class_name_short = CLASS_NAMES_SHORT[predicted_index]
        class_info = CLASS_DETAILS[class_name_short]
        
        return {
            'short_name': class_name_short,
            'full_name': class_info['full_name'],
            'description': class_info['description'],
            'confidence': float(confidence)
        }
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        return None