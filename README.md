# 🌿 DeepAgri-Diagnostic: Scalable Crop Disease Detection System

A high-performance computer vision and deep learning pipeline designed to identify crop types and diagnose foliage diseases across 38 distinct agricultural classifications. Built on top of an optimized, unfrozen **MobileNetV3-Small** architecture, this project integrates an automated data ingestion pipeline with a real-time web diagnostic dashboard.

### 📊 Performance Milestone
* **Classification Accuracy:** **95%** reached over a fine-tuned 10-epoch training schedule.
* **Architecture:** MobileNetV3-Small Backbone (Transfer Learning with custom Dense classification head).
* **Interface:** Streamlit web app with dynamic probability metrics.

---

## 🏗️ Core System Architecture & Technologies Used

* **Deep Learning Framework:** `TensorFlow` & `Keras` for layer architecture, parameter optimization, and matrix weights management.
* **Visual Backbone:** `MobileNetV3` chosen for its ultra-lightweight footprint, optimized floating-point efficiency, and fast CPU inference execution times.
* **Data Ingestion Pipeline:** `ImageDataGenerator` configured for real-time batch-streaming (Batch Size = 32) directly from storage sectors to prevent memory/RAM bottlenecks.
* **Image Processing Engine:** `NumPy` and `Pillow (PIL)` for array transformations, shape resizing to (224, 224, 3), and RGB normalization vectors.
* **Application Layer:** `Streamlit` for a clean, zero-latency micro-frontend dashboard displaying live confidence analytics.

---

## 🛠️ Engineering Breakthrough: Resolving Preprocessing Mismatches

During initial deployment, the model encountered a critical **Preprocessing Mismatch** where dashboard accuracy stagnated around **26%** due to unaligned pixel scaling. 

### The Fix:
The training pipeline was originally parsing images using standard `1./255` scalar normalization. However, MobileNetV3 expects inputs explicitly scaled between `[-1, 1]` via its specialized internal color-space offsets. 

By replacing the custom division with the native `tensorflow.keras.applications.mobilenet_v3.preprocess_input` function across both the training script (`train.py`) and inference model (`app_model.py`), the mathematical input signatures were aligned perfectly. Extending the training timeline to 10 epochs allowed the unfrozen convolutional layers to converge seamlessly, boosting the real-world validation success rate to **95%**.

---

## 📁 Repository Blueprint

```text
├── train.py          # Data pipeline ingestion, model architecture initialization, and training loop execution
├── app.py            # Streamlit web UI routing, drag-and-drop file stream handling, and metric layouts
├── app_model.py      # Core inference engine utilizing aligned image matrix preprocessing math
└── requirements.txt  # Project library dependency environment configurations
