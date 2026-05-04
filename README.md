# 👔 Event-Based Outfit Recommendation System

A deep learning–powered web application that recommends outfits based on event type, gender, and visual similarity. Users can either select preferences or upload an outfit image to get personalized recommendations.

🚀 Features
🎯 Event-based outfit filtering (e.g., party, casual, formal)
👤 Gender-specific recommendations
🖼️ Image-based similarity search using CNN
⚡ Fast feature extraction with cached embeddings
🌐 Interactive UI built with Streamlit
🧠 How It Works
A trained CNN model (event_outfit_cnn.h5) extracts features from outfit images.
Features are precomputed for dataset images.
If a user uploads an image:
Features are extracted
Cosine similarity is computed against dataset
Top similar outfits are recommended
If no image is uploaded:
Recommendations are based on selected event + gender
📁 Project Structure
project/
│
├── app.py                  # Main Streamlit app :contentReference[oaicite:0]{index=0}
├── event_outfit_cnn.h5     # Trained CNN model
├── label_encoder.pkl       # Label encoder
├── styless.csv             # Dataset (metadata)
├── model.ipynb             # Training notebook
├── img/                    # Outfit images (IMPORTANT)
│   ├── 1.jpg
│   ├── 2.jpg
│   └── ...
└── README.md
⚙️ Requirements

Create a requirements.txt file:

streamlit
tensorflow
numpy
pandas
scikit-learn
pillow
▶️ How to Run
1. Clone or download the project
git clone <your-repo-url>
cd project
2. Install dependencies
pip install -r requirements.txt
3. Ensure files are in place

Check:

event_outfit_cnn.h5
label_encoder.pkl
styless.csv
img/ folder (with images)

⚠️ If img/ is missing or empty → app will not work correctly.

4. Run the app
streamlit run app.py
5. Open in browser

Streamlit will automatically open:

http://localhost:8501
📊 Input Options
Option 1: Manual Selection
Select Gender
Select Event
Get recommendations
Option 2: Image Upload
Upload outfit image
System finds visually similar outfits
Filters results by event + gender
⚠️ Known Limitations
If dataset images are missing → similarity won’t work
Filtering after similarity can return empty results
Model input size is fixed (128×128)
🔧 Possible Improvements
Add fallback if no filtered recommendations found
Use a better similarity model (e.g., ResNet, CLIP)
Deploy on cloud (Streamlit Cloud / AWS)
Add pagination or ranking scores
Improve dataset quality & labeling
✅ Confidence Assessment
Code logic: High confidence (~90%)
Runtime success depends on:
Correct file paths
Presence of img/ dataset
Model compatibility
