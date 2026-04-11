# 🛍️ Product Recommendation System

A complete **Machine Learning-based Product Recommendation System** built using **Collaborative Filtering (SVD)**.
This project provides multiple interfaces including **Terminal, Web (Flask), and Desktop GUI (Tkinter)** for interacting with the recommendation engine.

---

## 🚀 Project Overview

This system analyzes user-product interactions and predicts products a user is likely to prefer.
It uses **SVD (Singular Value Decomposition)** from the `scikit-surprise` library to generate personalized recommendations.

---

## ✨ Features

* 🔹 Collaborative Filtering using SVD
* 🔹 Terminal-based interactive menu
* 🔹 Flask Web Application
* 🔹 Tkinter Desktop GUI
* 🔹 Add new user ratings dynamically
* 🔹 Retrain model with updated data
* 🔹 Real-time recommendation generation

---

## 📸 Application Preview

<img src="screenshot.png" width="900">

---

## 🧠 How It Works

1. Load user-product-rating dataset
2. Convert data into user-item matrix
3. Train SVD model on dataset
4. Predict ratings for unseen products
5. Recommend top products to users

---

## 🛠️ Tech Stack

* **Language:** Python
* **Libraries:**

  * Pandas
  * NumPy
  * Scikit-Surprise
  * Flask
  * Tkinter

---

## 📂 Project Structure

```bash id="3u8xzt"
Product-Recommendation-System/
│── Recommends_products.py
│── screenshot.png
│── README.md
│── ratings_data.csv
│── svd_model.pkl
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash id="ffh8cc"
git clone https://github.com/Shubhampanwar20/Recommends-products.py
cd Recommends-products.py
```

### 2️⃣ Create Virtual Environment (Recommended)

```bash id="eb4ixq"
conda create -n recsys python=3.10
conda activate recsys
```

### 3️⃣ Install Dependencies

```bash id="95v2be"
pip install pandas numpy==1.24.4 scikit-surprise flask
```

---

## ▶️ How to Run

```bash id="yl9dw1"
python Recommends_products.py
```

### Choose Interface:

* `1` → Terminal Interface
* `2` → Flask Web App
* `3` → Tkinter GUI

---

## 🌐 Running Web App

After selecting option `2`, open:

```id="p0oaqd"
http://127.0.0.1:5000
```

---

## 📊 Example Output

* Laptop — Predicted Rating: 4.09
* Monitor — Predicted Rating: 3.96
* Keyboard — Predicted Rating: 3.95

---

## 🔮 Future Improvements

* 🔹 Add product images
* 🔹 Improve UI using Bootstrap
* 🔹 Deploy on cloud (Render / AWS)
* 🔹 Use deep learning models
* 🔹 Add user authentication

---

## 👨‍💻 Author

**Shubham Panwar**

* GitHub: https://github.com/Shubhampanwar20

---

## ⭐ Support

If you like this project, give it a ⭐ on GitHub!
