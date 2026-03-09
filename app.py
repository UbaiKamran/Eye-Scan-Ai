import streamlit as st
import tensorflow as tf
from tensorflow.keras import models, layers
import numpy as np
from PIL import Image
import io
import os

# Define the path to the saved model in the new Keras format
MODEL_PATH = 'eyescan_ai_model3.0.keras'

# --- 1. Model Loading --- (Robust loading of the complete model)
@st.cache_resource
def load_model_architecture_and_weights():
    # Define the model architecture explicitly
    base_model = tf.keras.applications.EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False # Freeze the base model

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dense(4, activation='softmax') # 4 classes: Normal, DR, Cataract, Glaucoma
    ])

    # Compile the model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    try:
        # Attempt to load only the weights into the pre-defined architecture
        if os.path.exists(MODEL_PATH):
            model.load_weights(MODEL_PATH)
            st.success("Model weights loaded successfully!")
        else:
            st.warning(f"Model file not found at {MODEL_PATH}. Using untrained model architecture (predictions will be random).")

    except Exception as e:
        st.error(f"Error loading model weights from {MODEL_PATH}: {e}. Using untrained model architecture (predictions will be random).")

    return model

# Load the model (architecture + weights if available)
model = load_model_architecture_and_weights()

# --- 2. Class Labels ---
class_labels = ['Normal', 'Diabetic Retinopathy', 'Cataract', 'Glaucoma']

# --- 3. Image Preprocessing Function ---
# @st.cache_data
def preprocess_image(image):
    # Ensure image is a PIL Image
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    # Convert PIL Image to TensorFlow tensor
    # Ensure the image has 3 channels if it's grayscale
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image = tf.convert_to_tensor(np.array(image), dtype=tf.float32)

    # Resize image to 224x224
    image = tf.image.resize(image, (224, 224))

    # Normalize pixel values to [0, 1]
    image = image / 255.0

    # Expand dimensions to add a batch dimension (e.g., from (224, 224, 3) to (1, 224, 224, 3))
    image = tf.expand_dims(image, axis=0)

    return image

# --- 4. Prediction Function ---
# Removed @st.cache_data as PIL Image is unhashable and input changes dynamically
def predict_image_condition(image_data):
    # Preprocess the image
    preprocessed_image = preprocess_image(image_data)

    # Get raw predictions (probabilities)
    predictions = model.predict(preprocessed_image, verbose=0) # verbose=0 to suppress Keras output

    # Determine predicted class index and confidence
    predicted_class_index = np.argmax(predictions[0])
    confidence_score = np.max(predictions[0]) * 100

    # Get the predicted class label
    predicted_label = class_labels[predicted_class_index]

    return predicted_label, confidence_score

# --- 5. Local Rule-Based Explanation and Recommendation Function ---
def generate_local_explanation_and_recommendation(predicted_label, confidence_score):
    """
    Generates a patient-friendly medical explanation and recommendation based on local rules.

    Args:
        predicted_label (str): The predicted eye condition label.
        confidence_score (float): The model's confidence score for the prediction (0-100).

    Returns:
        str: A patient-friendly explanation and recommendation.
    """
    # Base explanation summarizing general info about the predicted_label and basic eye health recommendations
    base_explanation = f"Based on the analysis, the predicted eye condition is '{predicted_label}'. It is always good practice to maintain regular eye check-ups and a healthy lifestyle for overall eye well-being."

    # Implement conditional logic for lower confidence
    if confidence_score < 80:
        warning_message = (
            f"\n\nIMPORTANT: The AI model's confidence for this preliminary assessment is {confidence_score:.2f}%. "
            "This is an automated finding and not a substitute for professional medical advice. "
            "A thorough consultation with an ophthalmologist or eye care professional is strongly "
            "recommended for an accurate diagnosis and a personalized treatment plan."
        )
        return base_explanation + warning_message
    else:
        return base_explanation

# --- 6. Streamlit UI ---
st.set_page_config(page_title="EyeScan AI Prototype", page_icon="👁️")

st.markdown(
    "<h2 style='text-align:center;'>👁️ EyeScan AI | External Eye Disease Detection</h2>",
    unsafe_allow_html=True
)
st.info("""
EyeScan AI is a prototype deep learning system designed for preliminary external eye condition assessment. 
This system is developed for academic demonstration purposes only.
""")
st.write("Upload an eye image to get a preliminary assessment for eye conditions (Normal, Diabetic Retinopathy, Cataract, Glaucoma).")
st.write("--- DISCLAIMER: This is an AI prototype for academic evaluation and is not a substitute for professional medical advice. ---")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read the image file
    image = Image.open(io.BytesIO(uploaded_file.read()))

    # Replaced use_column_width=True with width=None as per deprecation warning
    st.image(image, caption='Uploaded Image', width=400)
    st.write("")
    st.subheader("Analyzing image...")

    # Perform prediction
    predicted_label, confidence_score = predict_image_condition(image)

    st.success(f"""
    Prediction Result

    Disease: {predicted_label}
    Confidence: {confidence_score:.2f}%
    """)

    # Generate and display explanation
    explanation_text = generate_local_explanation_and_recommendation(predicted_label, confidence_score)
    st.info(explanation_text)

    if confidence_score < 80:
        st.warning("***Reminder:*** The AI's confidence is below 80%. A medical professional's consultation is highly recommended.")

else:
    st.write("Please upload an eye image to start the analysis.")

st.markdown("""
---
**Note:** This AI system is a research prototype and should not be used for clinical diagnosis.
""")