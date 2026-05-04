# 👔 Event-Based Outfit Recommendation System

A deep learning–powered web app that recommends outfits based on event type, gender, and visual similarity using a CNN model.

---

## 🚀 Features

- Event-based outfit recommendations
- Gender-specific filtering
- Image similarity search (upload your outfit)
- Fast feature extraction with caching
- Interactive UI using Streamlit

---

## 🧠 How It Works

- A CNN model (`event_outfit_cnn.h5`) extracts image features
- Dataset images are preprocessed and stored as embeddings
- If user uploads an image:
  - Features are extracted
  - Cosine similarity is computed
  - Top similar outfits are recommended
- If no image is uploaded:
  - Recommendations are based on selected event + gender

---

## 📁 Project Structure
project/
│
├── app.py
├── event_outfit_cnn.h5
├── label_encoder.pkl
├── styless.csv
├── model.ipynb
├── img/
│ ├── 1.jpg
│ ├── 2.jpg
│ └── ...
└── README.md


---

## ⚙️ Requirements

Create a `requirements.txt` file:
streamlit
tensorflow
numpy
pandas
scikit-learn
pillow


---

## ▶️ How to Run

### 1. Clone the repository
git clone <your-repo-url>
cd project


### 2. Install dependencies
pip install -r requirements.txt


### 3. Make sure required files exist

- `event_outfit_cnn.h5`
- `label_encoder.pkl`
- `styless.csv`
- `img/` folder with images

---

### 4. Run the app
streamlit run app.py


## 📊 Usage

### Option 1: Manual Selection
- Select Gender
- Select Event
- Get recommendations

### Option 2: Image Upload
- Upload an outfit image
- Get visually similar outfit suggestions

---

## ➕ Adding More Data

To expand the dataset:

1. Add new images to the `img/` folder  
   Example:
   img/101.jpg
    img/102.jpg

2. Add corresponding entries in `styless.csv` with matching `id`  
Example:
id,gender,style
101,men,casual
102,women,party
    


⚠️ Important:
- Image name **must match the id** in CSV (e.g., `101.jpg` → id = 101)
- Keep format consistent
- Supported formats: `.jpg`, `.png`

---

## ⚠️ Limitations

- Requires dataset images to exist
- Filtering after similarity may return empty results
- Model input size fixed at 128×128

---

## 🔧 Future Improvements

- Better model (ResNet / CLIP)
- Improve recommendation filtering
- Add ranking scores
- Deploy online
- Enhance UI/UX

---

## 📌 Notes

- First run may take time (feature extraction)
- Uses caching for faster repeated runs
