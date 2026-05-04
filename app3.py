# app.py
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import os
from tensorflow.keras.preprocessing import image
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image

# Load model and metadata
model = tf.keras.models.load_model("event_outfit_cnn.h5")

# Define model input shape manually before feature extraction
model.build((None, 128, 128, 3))
feature_extractor = tf.keras.models.Model(model.layers[0].input, model.layers[-2].output)

# Load label encoder
with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# Load dataset
df = pd.read_csv("styless.csv")
df['image_path'] = df['id'].apply(lambda x: f"img/{x}.jpg")
df.rename(columns={'style': 'event_type'}, inplace=True)

# Precompute features for all dataset images

@st.cache_resource
def compute_features():
    features = []
    ids = []
    for _, row in df.iterrows():
        img_path = row['image_path']
        if os.path.exists(img_path):
            img = image.load_img(img_path, target_size=(128, 128))
            img_array = image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            feature = feature_extractor.predict(img_array, verbose=0)
            features.append(feature.flatten())
            ids.append(row['id'])
    return np.array(features), ids

all_features, all_ids = compute_features()


st.set_page_config(page_title="Event-Based Outfit Recommendation", layout="wide")
st.title("Event-Based Outfit Recommendation System")

st.markdown("### Select your gender and event, or upload an outfit image for personalized recommendations.")

gender = st.selectbox("Select Gender", df['gender'].unique().tolist())
event_choice = st.selectbox("Select Event", df['event_type'].unique().tolist())
uploaded_file = st.file_uploader("Upload an outfit image for reference", type=["jpg", "png", "jpeg"])

if st.button("Submit"):
    st.markdown("---")

    if uploaded_file:
        # Save and display uploaded image
        with open("temp_user.jpg", "wb") as f:
            f.write(uploaded_file.getbuffer())
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Outfit", width=250)

        # Extract features from uploaded image
        img = image.load_img("temp_user.jpg", target_size=(128, 128))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        user_feature = feature_extractor.predict(img_array, verbose=0).flatten()

        # Compute cosine similarity between uploaded image and all dataset images
        similarity_scores = cosine_similarity([user_feature], all_features)[0]
        top_indices = np.argsort(similarity_scores)[::-1][:6]  # Top 6 similar outfits

        # Get top matching outfits filtered by gender + event
        recommended = df[df['id'].isin([all_ids[i] for i in top_indices])]
        recommended = recommended[(recommended['gender'] == gender) & (recommended['event_type'] == event_choice)]

        st.subheader("🎯 Recommended Outfits Similar to Uploaded Image:")
        if not recommended.empty:
            cols = st.columns(3)
            for i, (_, row) in enumerate(recommended.iterrows()):
                with cols[i % 3]:
                    st.image(row['image_path'], use_container_width=True, caption=f"{row['event_type'].capitalize()} outfit")
        else:
            st.warning("No similar outfits found for this gender and event.")
    else:
        # Normal event-based recommendations if no image uploaded
        filtered = df[(df['event_type'] == event_choice) & (df['gender'] == gender)]
        st.subheader(f"Recommended {gender.capitalize()} Outfits for {event_choice.capitalize()}:")
        cols = st.columns(4)
        for i, (_, row) in enumerate(filtered.iterrows()):
            with cols[i % 4]:
                st.image(row['image_path'], use_container_width=True, caption=row['event_type'])
