#!/usr/bin/env python3
"""
recommend_all_interfaces.py

Single-file project that provides:
 - Collaborative Filtering (SVD) recommendation engine
 - Terminal menu-based interface
 - Flask web interface (runs a local web server)
 - Tkinter desktop GUI interface

Choose option 1/2/3 in the menu to run the desired interface.
"""

import os
import pickle
import threading
import webbrowser
from pathlib import Path

import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy

# GUI & Web libraries
try:
    from flask import Flask, request, render_template_string, redirect, url_for
except Exception:
    Flask = None

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
except Exception:
    tk = None

# ---------------------------
# 1. Dataset + Model Helpers
# ---------------------------

def build_sample_dataset():
    """Return a pandas DataFrame with a larger sample dataset (users, products, ratings)."""
    data = [
        # basic block repeated to create > 60 ratings
        ['A','Laptop',5], ['A','Mouse',3], ['A','Headphones',4], ['A','Keyboard',4],
        ['B','Laptop',4], ['B','Keyboard',5], ['B','Mouse',4], ['B','Headphones',3],
        ['C','Laptop',3], ['C','Mouse',5], ['C','Keyboard',3], ['C','Headphones',4],
        ['D','Laptop',5], ['D','Mouse',4], ['D','Headphones',4], ['D','Keyboard',2],
        ['E','Laptop',4], ['E','Mouse',4], ['E','Headphones',5], ['E','Keyboard',5],
        ['F','Laptop',2], ['F','Mouse',3], ['F','Keyboard',4], ['F','Headphones',2],
        ['G','Laptop',5], ['G','Mouse',4], ['G','Keyboard',5], ['G','Headphones',4],
        ['H','Laptop',3], ['H','Mouse',2], ['H','Keyboard',4], ['H','Headphones',3],
        ['I','Laptop',4], ['I','Mouse',5], ['I','Keyboard',4], ['I','Headphones',5],
        ['J','Laptop',5], ['J','Mouse',4], ['J','Keyboard',5], ['J','Headphones',4],
        ['K','Laptop',1], ['K','Mouse',2], ['K','Keyboard',2], ['K','Headphones',3],
        ['L','Laptop',4], ['L','Mouse',3], ['L','Keyboard',5], ['L','Headphones',4],
        # add a few extra users/products for variety
        ['M','Monitor',4], ['N','Monitor',5], ['O','MousePad',4], ['P','MousePad',3],
        ['A','Monitor',4], ['B','Monitor',3], ['C','Monitor',4], ['D','MousePad',2],
        ['E','MousePad',5], ['F','Monitor',2], ['G','MousePad',4], ['H','Monitor',3]
    ]
    df = pd.DataFrame(data, columns=['UserID','ProductID','Rating'])
    # ensure types correct
    df['Rating'] = df['Rating'].astype(float)
    return df

MODEL_PATH = Path("svd_model.pkl")
DATA_CSV = Path("ratings_data.csv")

def train_and_save_model(df, force_retrain=False):
    """Train SVD on df and save to disk. Returns the trained model and RMSE on a test split."""
    if MODEL_PATH.exists() and not force_retrain:
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            # for safety, check shape of dataset; still return loaded model with None RMSE
            return model, None
        except Exception:
            pass

    reader = Reader(rating_scale=(1, 5))
    dataset = Dataset.load_from_df(df[['UserID','ProductID','Rating']], reader)
    trainset, testset = train_test_split(dataset, test_size=0.2, random_state=42)
    model = SVD()
    model.fit(trainset)
    predictions = model.test(testset)
    rmse = accuracy.rmse(predictions, verbose=False)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    return model, rmse

def load_model():
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None

def recommend_products(model, df, user_id, top_n=5):
    """Return top_n (product, predicted_rating) for user_id using model and df product list."""
    all_products = df['ProductID'].unique()
    rated = df.loc[df['UserID']==user_id, 'ProductID'].unique()
    to_predict = [p for p in all_products if p not in rated]
    preds = []
    for p in to_predict:
        try:
            est = model.predict(user_id, p).est
        except Exception:
            # if model cannot predict (unknown user/item), skip
            continue
        preds.append((p, est))
    preds.sort(key=lambda x: x[1], reverse=True)
    return preds[:top_n]

# ---------------------------
# 2. Terminal Interface
# ---------------------------

def terminal_ui(df, model):
    """Simple text UI inside terminal."""
    while True:
        print("\n==== Recommendation System (Terminal UI) ====")
        print("1. Show users")
        print("2. Show products")
        print("3. Recommend for a user")
        print("4. Add new rating")
        print("5. Retrain model")
        print("6. Exit to main menu")
        choice = input("Select option: ").strip()
        if choice == '1':
            print("\nUsers:", ', '.join(sorted(df['UserID'].unique())))
        elif choice == '2':
            print("\nProducts:", ', '.join(sorted(df['ProductID'].unique())))
        elif choice == '3':
            uid = input("Enter user id: ").strip()
            if uid not in df['UserID'].unique():
                print("User not found. You can add ratings for a new user via option 4.")
                continue
            recs = recommend_products(model, df, uid, top_n=5)
            if not recs:
                print("No recommendations available (user rated everything or unknown).")
            else:
                print(f"\nTop recommendations for {uid}:")
                for item,score in recs:
                    print(f" -> {item} (Predicted Rating: {score:.2f})")
        elif choice == '4':
            uid = input("UserID: ").strip()
            pid = input("ProductID: ").strip()
            try:
                rating = float(input("Rating (1-5): ").strip())
            except ValueError:
                print("Invalid rating; must be number 1-5.")
                continue
            df.loc[len(df)] = [uid, pid, rating]
            # save dataset
            df.to_csv(DATA_CSV, index=False)
            print("Rating added and saved to ratings_data.csv")
        elif choice == '5':
            print("Retraining model...")
            model, rmse = train_and_save_model(df, force_retrain=True)
            print(f"Retrained. RMSE on hold-out: {rmse:.4f}" if rmse else "Retrained.")
        elif choice == '6':
            print("Returning to main menu...")
            break
        else:
            print("Invalid choice. Try again.")

# ---------------------------
# 3. Flask Web Interface
# ---------------------------

FLASK_TEMPLATE = """
<!doctype html>
<html>
<head>
  <title>Recommendation System — Flask UI</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 30px; }
    .card { border: 1px solid #ddd; padding: 16px; border-radius: 8px; margin-bottom: 12px; }
    label { display:block; margin:8px 0 4px; }
    select, input[type=text] { padding:6px; width: 250px; }
    button { padding:8px 12px; margin-top:8px; }
  </style>
</head>
<body>
  <h1>Product Recommendation System (Flask)</h1>
  <div class="card">
    <form method="post" action="/">
      <label for="user">Select user</label>
      <select name="user" id="user">
        {% for u in users %}
          <option value="{{u}}" {% if selected_user==u %}selected{% endif %}>{{u}}</option>
        {% endfor %}
      </select>
      <br/>
      <button type="submit">Get Recommendations</button>
    </form>
  </div>

  {% if recs %}
  <div class="card">
    <h3>Recommendations for {{selected_user}}</h3>
    <ol>
    {% for item,score in recs %}
      <li>{{item}} — Predicted Rating: {{'%.2f'|format(score)}}</li>
    {% endfor %}
    </ol>
  </div>
  {% endif %}

  <div class="card">
    <h3>Add rating</h3>
    <form method="post" action="/addrating">
      <label>UserID</label>
      <input name="uid" required />
      <label>ProductID</label>
      <input name="pid" required />
      <label>Rating (1-5)</label>
      <input name="rating" required />
      <br/>
      <button type="submit">Add Rating</button>
    </form>
  </div>

  <div class="card">
    <a href="/retrain">Retrain model (rebuild with current data)</a>
  </div>

  <div style="margin-top:20px; color:#666;">
    <small>Dataset rows: {{nrows}} — Model file: {{model_file}}</small>
  </div>
</body>
</html>
"""

def run_flask_app(df, model_loader):
    """Start a Flask server that displays recommendations. model_loader is a callable to get model."""
    if Flask is None:
        print("Flask library is not installed. Please pip install flask and retry.")
        return

    app = Flask(__name__)

    # Keep df in closure; to persist changes, we update the df object and optionally save to CSV.
    @app.route("/", methods=["GET","POST"])
    def index():
        users = sorted(df['UserID'].unique())
        selected_user = users[0] if users else None
        recs = None
        if request.method == "POST":
            selected_user = request.form.get("user", selected_user)
            model = model_loader()
            recs = recommend_products(model, df, selected_user, top_n=10)
        return render_template_string(FLASK_TEMPLATE, users=users, recs=recs, selected_user=selected_user, nrows=len(df), model_file=str(MODEL_PATH))

    @app.route("/addrating", methods=["POST"])
    def addrating():
        uid = request.form.get("uid").strip()
        pid = request.form.get("pid").strip()
        try:
            rating = float(request.form.get("rating"))
        except Exception:
            rating = None
        if uid and pid and rating is not None:
            df.loc[len(df)] = [uid, pid, rating]
            df.to_csv(DATA_CSV, index=False)
        return redirect(url_for('index'))

    @app.route("/retrain")
    def retrain():
        model, rmse = train_and_save_model(df, force_retrain=True)
        return f"Model retrained. RMSE: {rmse:.4f}. <a href='/'>Back</a>"

    # Run Flask in current thread (blocking). Open browser automatically.
    port = 5000
    url = f"http://127.0.0.1:{port}/"
    print(f"Starting Flask app at {url} (Ctrl+C to stop). Opening browser...")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(port=port, debug=False, use_reloader=False)

# ---------------------------
# 4. Tkinter GUI Interface
# ---------------------------

def run_tkinter_app(df, model_loader):
    if tk is None:
        print("tkinter not available in this Python build.")
        return

    root = tk.Tk()
    root.title("Recommendation System (Tkinter)")

    frm = ttk.Frame(root, padding=12)
    frm.grid()

    ttk.Label(frm, text="Select user:").grid(column=0, row=0, sticky="w")
    user_var = tk.StringVar()
    users = sorted(df['UserID'].unique().tolist())
    if users:
        user_var.set(users[0])
    user_menu = ttk.Combobox(frm, textvariable=user_var, values=users, state="readonly", width=20)
    user_menu.grid(column=1, row=0)

    result_box = tk.Text(frm, width=50, height=10, wrap="word")
    result_box.grid(column=0, row=2, columnspan=2, pady=10)

    def show_recs():
        uid = user_var.get().strip()
        if not uid:
            messagebox.showinfo("Info", "No user selected.")
            return
        model = model_loader()
        recs = recommend_products(model, df, uid, top_n=8)
        result_box.delete("1.0", tk.END)
        if not recs:
            result_box.insert(tk.END, "No recommendations available.")
            return
        result_box.insert(tk.END, f"Top recommendations for {uid}:\n\n")
        for item,score in recs:
            result_box.insert(tk.END, f" - {item}  (Predicted: {score:.2f})\n")

    def add_rating_window():
        wr = tk.Toplevel(root)
        wr.title("Add Rating")
        ttk.Label(wr, text="UserID:").grid(column=0,row=0)
        uid_e = ttk.Entry(wr); uid_e.grid(column=1,row=0)
        ttk.Label(wr, text="ProductID:").grid(column=0,row=1)
        pid_e = ttk.Entry(wr); pid_e.grid(column=1,row=1)
        ttk.Label(wr, text="Rating 1-5:").grid(column=0,row=2)
        r_e = ttk.Entry(wr); r_e.grid(column=1,row=2)
        def save_rating():
            uid = uid_e.get().strip(); pid = pid_e.get().strip()
            try:
                r = float(r_e.get().strip())
            except Exception:
                messagebox.showerror("Error","Invalid rating")
                return
            df.loc[len(df)] = [uid,pid,r]
            df.to_csv(DATA_CSV, index=False)
            messagebox.showinfo("Saved","Rating saved.")
            wr.destroy()
        ttk.Button(wr, text="Save", command=save_rating).grid(column=0,row=3,columnspan=2,pady=6)

    ttk.Button(frm, text="Get Recommendations", command=show_recs).grid(column=0,row=1, pady=6)
    ttk.Button(frm, text="Add Rating", command=add_rating_window).grid(column=1,row=1, pady=6)
    ttk.Button(frm, text="Retrain Model", command=lambda: (train_and_save_model(df, force_retrain=True), messagebox.showinfo("OK","Model retrained."))).grid(column=0,row=3, pady=6)

    root.mainloop()

# ---------------------------
# 5. Main menu and orchestration
# ---------------------------

def main_menu():
    # Load or build dataset
    if DATA_CSV.exists():
        try:
            df = pd.read_csv(DATA_CSV)
        except Exception:
            df = build_sample_dataset()
    else:
        df = build_sample_dataset()
        # save initial dataset so it's easy to edit later
        df.to_csv(DATA_CSV, index=False)

    # train or load model
    model, rmse = train_and_save_model(df, force_retrain=False)
    if rmse:
        print(f"Model trained (RMSE on hold-out): {rmse:.4f}")
    else:
        print("Model loaded from disk.")

    while True:
        print("\n========================")
        print("Recommendation System — Main Menu")
        print("========================")
        print("1) Terminal interface (text menu)")
        print("2) Web interface (Flask)")
        print("3) Desktop GUI (Tkinter)")
        print("4) Retrain model with current data")
        print("5) Exit")
        choice = input("Choose option (1-5): ").strip()
        if choice == '1':
            terminal_ui(df, model)
            # reload model (in case it was retrained)
            model = load_model() or model
        elif choice == '2':
            # run flask (blocking). We provide a loader that reads latest model each request.
            try:
                run_flask_app(df, lambda: load_model() or model)
            except Exception as e:
                print("Failed to start Flask app:", e)
        elif choice == '3':
            try:
                run_tkinter_app(df, lambda: load_model() or model)
            except Exception as e:
                print("Failed to start Tkinter GUI:", e)
        elif choice == '4':
            print("Retraining model...")
            model, rmse = train_and_save_model(df, force_retrain=True)
            print(f"Retrained. RMSE: {rmse:.4f}")
        elif choice == '5':
            print("Goodbye!")
            break
        else:
            print("Invalid input. Enter 1-5.")

if __name__ == "__main__":
    main_menu()
