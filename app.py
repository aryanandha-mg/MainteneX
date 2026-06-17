from flask import Flask, render_template, request, redirect, url_for, session, flash

import pickle
import pandas as pd
import sqlite3
import shap
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
import smtplib
from email.mime.text import MIMEText

app = Flask(__name__)
app.secret_key = "super_secret_key"
# Load models
with open("models/transformer_final_model.pkl", "rb") as f:
    transformer_model = pickle.load(f)

with open("models/transformer_label_encoder.pkl", "rb") as f:
    transformer_encoder = pickle.load(f)
    
with open("models/pipeline_final_model.pkl", "rb") as f:
    pipeline_model = pickle.load(f)

with open("models/pipeline_label_encoder.pkl", "rb") as f:
    pipeline_encoder = pickle.load(f)

print("All models loaded successfully")

#NORMALIZATION
def normalize_infrared(temp_c):
    min_temp = 30
    max_temp = 120
    value = (temp_c - min_temp) / (max_temp - min_temp)
    return max(0.0, min(1.0, value))


def normalize_loading(current_kw, rated_kw):
    # convert to loading percentage
    loading_percent = (current_kw / rated_kw) * 100

    # scale to dataset range (0–30)
    value = (loading_percent / 100) * 30

    # clamp to [0, 30]
    return max(0.0, min(30.0, value))

def get_user(email, password):
    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute(
        "SELECT * FROM users WHERE email=? AND password=?",
        (email, password)
    )

    user = cur.fetchone()
    conn.close()

    return user

#ADMIN
@app.route("/admin_login", methods=["GET","POST"])
def admin_login():

    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        user = get_user(email, password)  # your DB function

        if user and user[4] == "admin":
            session["user"] = user[1]
            session["role"] = user[4]
            return redirect("/admin")

        flash("Invalid admin credentials")

    return render_template("admin_login.html")

@app.route("/admin_logout")
def admin_logout():
    session.clear()
    return redirect("/admin_login")


@app.route('/admin')
def admin():

    # 🔒 1. Check login
    if "user" not in session:
        return redirect("/admin_login")   # send to admin login page

    # 🔒 2. Check role
    if session.get("role") != "admin":
        return "Access Denied", 403

    # ✅ 3. Your existing logic (unchanged)
    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute("SELECT id,name,email,role,status,deleted FROM users")
    users = cur.fetchall()

    cur.execute("""
    SELECT transformer_id,age,loading,infrared,oil_leak,
           risk_level,confidence,last_maintenance,last_inspection,created_by
    FROM transformers
    """)
    transformers = cur.fetchall()

    cur.execute("""
    SELECT pipeline_id,pipe_size,thickness,pressure,
           temperature,corrosion,risk_level,confidence,last_updated
    FROM pipelines
    """)
    pipelines = cur.fetchall()

    conn.close()

    return render_template(
        "admin.html",
        users=users,
        transformers=transformers,
        pipelines=pipelines
    )

@app.route("/approve_user/<int:id>")
def approve_user(id):

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute(
        "UPDATE users SET status='approved' WHERE id=?",
        (id,)
    )

    conn.commit()
    conn.close()

    flash("User approved successfully", "success")

    return redirect("/admin")

@app.route("/delete_user/<int:id>")
def delete_user(id):

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute(
        "UPDATE users SET deleted=1 WHERE id=?",
        (id,)
    )

    conn.commit()
    conn.close()

    flash("User marked as deleted", "info")

    return redirect("/admin")


# ======================
# explainable AI
# ======================
def explain_transformer_prediction(age, infrared, visual, oil_leak, loading):

    input_data = np.array([[age, infrared, visual, oil_leak, loading]])

    feature_names = ["Age", "Infrared Temp", "Visual Condition", "Oil Leak", "Load %"]

    explainer = shap.Explainer(transformer_model)
    shap_values = explainer(input_data)

    predicted_class = transformer_model.predict(input_data)[0]

    raw = shap_values.values[0]          # shape: (n_features, n_classes)
    if raw.ndim == 2:
        values = raw[:, predicted_class]  # pick only the predicted class
    else:
        values = raw                      # binary model fallback

    abs_vals = np.abs(values)
    sorted_idx = np.argsort(abs_vals)
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_values   = [values[i] for i in sorted_idx]
    colors = []
    for v in sorted_values:
        if v > 0:
          colors.append("#fb7185")   # soft red (increase risk)
        else:
          colors.append("#38bdf8") 

    fig, ax = plt.subplots(figsize=(8, 5))

# Background (match pipeline)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

# Bars (keep direction → use sorted_values, not abs)
    bars = ax.barh(
       sorted_features,
      sorted_values,
      color=colors,
      height=0.5
)

# Center line (important for direction)
    ax.axvline(0, color="#475569", linewidth=1, linestyle="--", alpha=0.6)

# Title (clean UI)
    ax.set_title(
    "Feature Impact on Prediction",
    color="#38bdf8",
    fontsize=13,
    fontweight="bold",
    pad=14
)

# Labels
    ax.set_xlabel(
    "Impact on Risk (SHAP Value)",
    color="#94a3b8",
    fontsize=10
)

# Axis styling
    ax.tick_params(axis='x', colors="#94a3b8", labelsize=9)
    ax.tick_params(axis='y', colors="#e2e8f0", labelsize=10)

# Remove borders
    for spine in ax.spines.values():
      spine.set_visible(False)

# Value labels (keep + / −)
    for bar, val in zip(bars, sorted_values):
      xpos = val + (0.05 if val >= 0 else -0.05)
      ax.text(
        xpos,
        bar.get_y() + bar.get_height()/2,
        f"{val:+.2f}",
        va="center",
        ha="left" if val >= 0 else "right",
        color="#f8fafc",
        fontsize=9,
        fontweight="bold"
    )

# Smooth finish
    for bar in bars:
      bar.set_alpha(0.9)

    plt.tight_layout()

    import time
    image_path = f"static/shap_transformer_{int(time.time())}.png"
    plt.tight_layout()
    plt.savefig(image_path, facecolor=fig.get_facecolor())
    plt.close()

    top_idx     = int(np.argmax(np.abs(values)))
    top_feature = feature_names[top_idx]
    direction   = "increasing" if values[top_idx] > 0 else "reducing"
    explanation = (f"The prediction is mainly driven by <b>{top_feature}</b>, "
                   f"which is {direction} the risk score the most.")

    return image_path, explanation

def explain_pipeline_prediction(pipe_size, thickness, material, grade,
                                 pressure, temperature, corrosion,
                                 thickness_loss, material_loss, time_years, condition):

    input_data = np.array([[pipe_size, thickness, material, grade, pressure,
                             temperature, corrosion, thickness_loss, material_loss,
                             time_years, condition]])

    feature_names = ["Pipe Size", "Wall Thickness", "Material", "Grade", "Pressure",
                     "Temperature", "Corrosion %", "Thickness Loss", "Material Loss",
                     "Service Age", "Condition"]

    explainer = shap.TreeExplainer(pipeline_model)
    shap_values = explainer(input_data)

    probs = pipeline_model.predict_proba(input_data)[0]
    predicted_class = np.argmax(probs)

    raw = shap_values.values[0]
    if raw.ndim == 2:
        values = raw[:, predicted_class]
    else:
        values = raw
    
    abs_vals = np.abs(values)
    sorted_idx = np.argsort(abs_vals)

    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_values   = [values[i] for i in sorted_idx]
    fig, ax = plt.subplots(figsize=(8, 5))

# Background
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

# Use absolute values (no negative direction)
    display_values = np.abs(sorted_values)

# Gradient colors (yellow → purple)
    colors = []
    for v in sorted_values:
        if v > 0:
            colors.append("#fb7185")   # soft red (increase risk)
        else:
            colors.append("#38bdf8")   # cyan (reduce risk)

# Bars
    bars = ax.barh(
       sorted_features,
       display_values,
       color=colors,
        height=0.5
)

# Title
    ax.set_title(
    "Feature Impact on Prediction",
    color="#38bdf8",
    fontsize=13,
    fontweight="bold",
    pad=14
)

# Labels
    ax.set_xlabel(
    "Impact Strength",
    color="#94a3b8",
    fontsize=10
)

# Style
    ax.tick_params(axis='x', colors="#94a3b8", labelsize=9)
    ax.tick_params(axis='y', colors="#e2e8f0", labelsize=10)

# Remove borders
    for spine in ax.spines.values():
     spine.set_visible(False)

# Value labels
    for bar, val in zip(bars, display_values):
       ax.text(
           val + 0.05,
          bar.get_y() + bar.get_height()/2,
         f"{val:.2f}",
         va="center",
         ha="left",
         color="#f8fafc",
         fontsize=9,
         fontweight="bold"
    )
    
    plt.tight_layout()
    for bar in bars:
           bar.set_linewidth(0)
    for bar in bars:
      bar.set_alpha(0.95)

    plt.tight_layout()

    import time
    image_path = f"static/shap_pipeline_{int(time.time())}.png"
    plt.tight_layout()
    plt.savefig(image_path, facecolor=fig.get_facecolor())
    plt.close()

    top_idx     = int(np.argmax(np.abs(values)))
    top_feature = feature_names[top_idx]
    direction   = "increasing" if values[top_idx] > 0 else "reducing"
    explanation = (f"The prediction is mainly driven by <b>{top_feature}</b>, "
                   f"which is {direction} the risk the most.")

    return image_path, explanation

# ======================
# Registeration
# ======================
@app.route("/register", methods=["GET","POST"])
def register():

    if request.method == "POST":

        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]
        role = request.form["role"]

        conn = sqlite3.connect("users.db")
        cur = conn.cursor()

        # Check if email already exists
        cur.execute("SELECT * FROM users WHERE email=?", (email,))
        existing_user = cur.fetchone()

        if existing_user:
            flash("Email already registered. Please login.", "danger")
            conn.close()
            return redirect(url_for("register"))

        # Insert new user
        cur.execute(
            "INSERT INTO users(name,email,password,role,status) VALUES(?,?,?,?,?)",
            (name,email,password,role,"pending")
        )

        conn.commit()
        conn.close()

        flash("Registration successful! Please login.", "success")

        return redirect(url_for("login"))

    return render_template("register.html")

@app.route("/")
def home():
    return redirect("/dashboard")

@app.route("/dashboard")
def dashboard():
    high = 0
    medium = 0
    low = 0

    return render_template(
        "dashboard.html",
        high=high,
        medium=medium,
        low=low
    )
# ======================
# Login Type Selection
# ======================
@app.route("/login", methods=["GET","POST"])
def login():

    if request.method == "POST":

        email = request.form["email"]
        password = request.form["password"]

        conn = sqlite3.connect("users.db")
        cur = conn.cursor()

        cur.execute(
            "SELECT * FROM users WHERE email=? AND password=?",
            (email, password)
        )

        user = cur.fetchone()
        conn.close()

        if user:

            # user[5] = status column
            if user[5] != "approved":
                flash("Your account is waiting for admin approval.", "warning")
                return redirect(url_for("login"))

            session["user"] = user[1]
            session["role"] = user[4]

            flash("Login successful!", "success")

            if user[4] == "transformer":
                return redirect(url_for("transformer_main"))

            elif user[4] == "pipeline":
                return redirect(url_for("pipeline_main"))

        else:
            flash("Invalid email or password.", "danger")

    return render_template("login.html", hide_about=True)


# ======================
# Pipeline Login
# ======================
@app.route("/login/pipeline")
def pipeline_login():

    if not session.get("user") or session.get("role") != "pipeline":
        return redirect(url_for("login"))

    return render_template("pipeline_main.html")

# ======================
# Logout
# ======================
@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))

# ======================
# Transformer Login
# ======================
@app.route("/transformer_main")
def transformer_main():

    if not session.get("user") or session.get("role") != "transformer":
        return redirect(url_for("login"))

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    # Total transformers
    cur.execute("SELECT COUNT(*) FROM transformers WHERE deleted=0")
    total_transformers = cur.fetchone()[0]

    # High risk transformers
    # High risk OR inspection overdue transformers
    cur.execute("""
    SELECT transformer_id, risk_level, last_inspection
     FROM transformers
     WHERE deleted=0
     AND (
     risk_level='High'
     OR (julianday('now') - julianday(last_inspection)) > 30
    )
    """)

    high_risk_list = cur.fetchall()
    high_risk = len(high_risk_list)

    # 🔹 Risk distribution for chart
    cur.execute("""
        SELECT risk_level, COUNT(*)
        FROM transformers
        GROUP BY risk_level
    """)
    
    risk_data = cur.fetchall()

    risk_counts = {"High":0, "Medium":0, "Low":0}

    for r in risk_data:
        risk_counts[r[0]] = r[1]

    # Dropdown for inspection
    cur.execute("SELECT transformer_id FROM transformers")
    transformers = cur.fetchall()

    conn.close()

    return render_template(
        "transformer_main.html",
        total_transformers=total_transformers,
        high_risk=high_risk,
        high_risk_list=high_risk_list,
        transformers=transformers,
        risk_counts=risk_counts
    )



@app.route("/transformer/risk", methods=["GET", "POST"])
def transformer():

    if not session.get("user") or session.get("role") != "transformer":
        return redirect(url_for("login"))

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    # fetch transformers for dropdown
    cur.execute("SELECT transformer_id FROM transformers")
    transformers = cur.fetchall()

    conn.close()

    return render_template(
        "transformer.html",
        transformers=transformers
    )

        
def get_recommendation(risk):
    if risk == "High":
        return "Immediate inspection required."
    elif risk == "Medium":
        return "Schedule maintenance soon."
    else:
        return "Routine monitoring recommended."
    
def predict_transformer_risk(transformer_id, age, infrared, visual, oil_leak, current_kva):

    input_data = [[age, infrared, visual, oil_leak, current_kva]]

    prediction = transformer_model.predict(input_data)[0]
    probabilities = transformer_model.predict_proba(input_data)[0]

    risk = transformer_encoder.inverse_transform([prediction])[0]

    # probability of predicted class
    confidence = round(probabilities[prediction] * 100, 2)

    return risk, confidence

@app.route("/transformer_history")
def transformer_history():

    if not session.get("user") or session.get("role") != "transformer":
        return redirect(url_for("login"))

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute("""
    SELECT
     transformer_id,
     infrared,
     visual,
     oil_leak,
     loading,
     risk_level,
     confidence,
     inspection_date
     FROM transformer_history
     ORDER BY inspection_date DESC
    """)

    history = cur.fetchall()

    conn.close()

    return render_template(
        "transformer_history.html",
        history=history
    )

def predict_pipeline_risk(pipe_size, thickness, material, grade,
                          pressure, temperature, corrosion,
                          thickness_loss, material_loss,
                          time_years, condition):

    input_data = [[
        pipe_size,
        thickness,
        material,
        grade,
        pressure,
        temperature,
        corrosion,
        thickness_loss,
        material_loss,
        time_years,
        condition
    ]]

    prediction = pipeline_model.predict(input_data)[0]

    probabilities = pipeline_model.predict_proba(input_data)[0]

    risk = pipeline_encoder.inverse_transform([prediction])[0]

    confidence = round(probabilities[prediction] * 100, 2)

    return risk, confidence




@app.route("/dashboard/pipeline", methods=["GET", "POST"])
def pipeline():

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    # get pipelines for dropdown
    cur.execute("SELECT pipeline_id FROM pipelines")
    pipelines = cur.fetchall()

    if request.method == "POST":

        pipeline_id = request.form["pipeline_id"]

        pressure = float(request.form["pressure"])
        temperature = float(request.form["temperature"])
        corrosion = float(request.form["corrosion"])
        thickness_loss = float(request.form["thickness_loss"])
        material_loss = float(request.form["material_loss"])
        time_years = float(request.form["time_years"])
        condition = int(request.form["condition"])

        # fetch design parameters from DB
        cur.execute("""
        SELECT pipe_size, thickness, material, grade
        FROM pipelines
        WHERE pipeline_id=?
        """, (pipeline_id,))

        row = cur.fetchone()

        if not row:
            flash("Pipeline not found", "danger")
            conn.close()
            return redirect(url_for("pipeline"))

        pipe_size, thickness, material, grade = row

        risk, confidence = predict_pipeline_risk(
            pipe_size,
            thickness,
            material,
            grade,
            pressure,
            temperature,
            corrosion,
            thickness_loss,
            material_loss,
            time_years,
            condition
        )

        recommendation = get_recommendation(risk)

        conn.close()

        return render_template(
            "result.html",
            asset_id=pipeline_id,
            risk=risk,
            confidence=confidence,
            recommendation=recommendation
        )

    conn.close()

    return render_template(
        "pipeline.html",
        pipelines=pipelines
    )

@app.route("/pipeline_list")
def pipeline_list():

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute("""
    SELECT 
    p.id,
    p.pipeline_id,
    p.pipe_size,
    p.thickness,
    p.material,
    p.grade,
    p.risk_level,
    p.last_updated,
    p.deleted
    FROM pipelines p
    """)

    pipelines = cur.fetchall()

    conn.close()

    return render_template(
        "pipeline_list.html",
        pipelines=pipelines
    )
#add pipeline
@app.route("/add_pipeline", methods=["GET", "POST"])
def add_pipeline():
    # 1. If the user clicks the 'Add' button, show the separate HTML page
    if request.method == "GET":
        return render_template("add_pipeline.html")

    # 2. If the user submits the form, process the data as before
    if request.method == "POST":
        pipeline_id = request.form["pipeline_id"]
        # Using .get() or setting defaults prevents errors if fields are empty
        pipe_size = float(request.form.get("pipe_size", 0))
        thickness = float(request.form.get("thickness", 0))
        material = int(request.form.get("material", 0))
        grade = int(request.form.get("grade", 0))

        conn = sqlite3.connect("users.db")
        cur = conn.cursor()

        # Ensure table exists (Good practice to keep this here)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS pipelines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pipeline_id TEXT,
                pipe_size REAL,
                thickness REAL,
                material INTEGER,
                grade INTEGER
            )
        """)

        cur.execute("""
            INSERT INTO pipelines
            (pipeline_id, pipe_size, thickness, material, grade)
            VALUES (?, ?, ?, ?, ?)
        """, (pipeline_id, pipe_size, thickness, material, grade))

        conn.commit()
        conn.close()

        flash("Pipeline registered successfully", "success")
        return redirect(url_for("pipeline_main"))
    
    
@app.route("/pipeline")
def pipeline_main():

    if not session.get("user"):
        return redirect("/login")

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute("SELECT pipeline_id FROM pipelines")
    pipelines = cur.fetchall()

    # High risk pipelines for alert banner
    cur.execute("""
        SELECT pipeline_id, risk_level, last_updated
        FROM pipelines
        WHERE risk_level='High'
    """)
    high_risk_list = cur.fetchall()
    high_risk = len(high_risk_list)

    conn.close()

    return render_template(
        "pipeline_main.html",
        pipelines=pipelines,
        high_risk=high_risk,
        high_risk_list=high_risk_list
    )
@app.route("/pipeline_history")
def pipeline_history():

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute("""
    SELECT pipeline_id,
           pressure,
           temperature,
           corrosion,
           thickness_loss,
           material_loss,
           time_years,
           condition,
           risk_level,
           confidence,
           inspection_date
    FROM pipeline_history
    ORDER BY inspection_date DESC
    """)

    history = cur.fetchall()

    conn.close()

    return render_template(
        "pipeline_history.html",
        history=history
    )

#inspection 
@app.route("/run_pipeline_inspection", methods=["POST"])
def run_pipeline_inspection():
    print("PIPELINE INSPECTION TRIGGERED")
    pipeline_id = request.form["pipeline_id"]
    pressure = float(request.form["pressure"])
    temperature = float(request.form["temperature"])
    corrosion = float(request.form["corrosion"])
    thickness_loss = float(request.form["thickness_loss"])
    material_loss = float(request.form["material_loss"])
    time_years = float(request.form["time_years"])
    condition = int(request.form["condition"])

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute("""
        SELECT pipe_size, thickness, material, grade
        FROM pipelines
        WHERE pipeline_id=?
    """, (pipeline_id,))

    row = cur.fetchone()

    if not row:
        flash("Pipeline not found", "danger")
        conn.close()
        return redirect(url_for("pipeline_main"))

    pipe_size, thickness, material, grade = row

    risk, confidence = predict_pipeline_risk(
        pipe_size, thickness, material, grade,
        pressure, temperature, corrosion,
        thickness_loss, material_loss,
        time_years, condition
    )

    if risk == "High":
        send_alert_email(pipeline_id, risk, confidence, "pipeline")

    # SHAP Explanation
    shap_image, explanation = explain_pipeline_prediction(
        pipe_size, thickness, material, grade,
        pressure, temperature, corrosion,
        thickness_loss, material_loss,
        time_years, condition
    )

    # Risk percent and health score
    
    risk_percent = confidence  # keep as-is (model confidence %)

# Priority based on RISK LABEL, not the confidence number
    if risk == "High":
     priority = "CRITICAL"
    elif risk == "Medium":
     priority = "MODERATE"
    else:
     priority = "LOW"

# Gauge percent also based on risk label
    if risk == "High":
      gauge_percent = 85
    elif risk == "Medium":
      gauge_percent = 50
    else:
     gauge_percent = 15

    health_score = int(100 - gauge_percent)

    # Update current pipeline state
    cur.execute("""
        UPDATE pipelines
        SET pressure=?,
            temperature=?,
            corrosion=?,
            thickness_loss=?,
            material_loss=?,
            time_years=?,
            condition=?,
            risk_level=?,
            confidence=?,
            last_updated=datetime('now','localtime')
        WHERE pipeline_id=?
    """, (
        pressure,
        temperature,
        corrosion,
        thickness_loss,
        material_loss,
        time_years,
        condition,
        risk,
        confidence,
        pipeline_id
    ))

    # Store inspection history
    cur.execute("""
        INSERT INTO pipeline_history
        (pipeline_id, pressure, temperature, corrosion,
        thickness_loss, material_loss, time_years,
        condition, risk_level, confidence, inspection_date)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now','localtime'))
   """, (
    pipeline_id,
    pressure,
    temperature,
    corrosion,
    thickness_loss,
    material_loss,
    time_years,
    condition,
    risk,
    confidence
   ))

    conn.commit()
    conn.close()

    return render_template(
        "result.html",
        asset_id=pipeline_id,
        risk=risk,
        confidence=confidence,
        recommendation=get_recommendation(risk),
        shap_image=shap_image,
        explanation=explanation,
        risk_percent=gauge_percent,
        health_score=health_score,
        priority=priority
    )

#Add Transformer (Asset Registration)
@app.route("/add_transformer", methods=["GET", "POST"])
def add_transformer():
    if session.get("role") != "transformer":
        return redirect("/login")

    # 1. If the user just clicked the link, show them the form page
    if request.method == "GET":
        return render_template("add_transformer.html")

    # 2. If the user clicked "Register", process the form data
    if request.method == "POST":
        transformer_id = request.form["transformer_id"]
        age = request.form["age"]
        rated_capacity = float(request.form["rated_capacity"])
        last_maintenance = request.form["last_maintenance"]

        conn = sqlite3.connect("users.db")
        cur = conn.cursor()

        cur.execute("""
            INSERT INTO transformers 
            (transformer_id, age,rated_capacity, last_maintenance, created_by) 
            VALUES (?, ?, ?, ?,?)
        """, (transformer_id, age,rated_capacity, last_maintenance, session["user"]))

        conn.commit()
        conn.close()

        flash("Transformer registered successfully", "success")
        return redirect("/transformer_main")
    



#Run Inspection + Prediction

@app.route("/run_inspection", methods=["POST"])
def run_inspection():

    transformer_id = request.form["transformer_id"]
    infrared_raw = float(request.form["infrared"])
    visual = int(request.form["visual"])
    oil_leak = int(request.form["oil_leak"])
    current_kva = float(request.form["loading"])

    # Get transformer age
    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute("""
       SELECT age, rated_capacity
       FROM transformers 
       WHERE transformer_id=?
       """, 
       (transformer_id,))

    row = cur.fetchone()

    if not row:
        flash("Transformer not found", "danger")
        return redirect("/transformer")

    age = row[0]
    rated_capacity = row[1]

    loading = normalize_loading(current_kva, rated_capacity)
    infrared_norm = normalize_infrared(infrared_raw)

    risk, confidence = predict_transformer_risk(
        transformer_id,
        age,
        infrared_norm,
        visual,
        oil_leak,
        loading
    )
    if risk == "High":
     send_alert_email(transformer_id, risk, confidence, "transformer")

    # AFTER:
    risk_percent = confidence  # keep as-is (model confidence %)

    # Priority based on RISK LABEL, not the confidence number
    if risk == "High":
     priority = "CRITICAL"
    elif risk == "Medium":
     priority = "MODERATE"
    else:
     priority = "LOW"

    # Gauge percent also based on risk label
    if risk == "High":
     gauge_percent = 85
    elif risk == "Medium":
     gauge_percent = 50
    else:
     gauge_percent = 15

    health_score = int(100 - gauge_percent)
    shap_image, explanation = explain_transformer_prediction(
       age,
       infrared_norm,
       visual,
       oil_leak,
       loading
    )
    
    # Update current transformer state
    cur.execute("""
    UPDATE transformers
    SET
     infrared=?,
     visual=?,
     oil_leak=?,
     loading=?,
     risk_level=?,
     confidence=?,
     last_inspection=datetime('now','localtime'),
     last_maintenance=DATE('now'),
     last_updated=datetime('now','localtime')
     WHERE transformer_id=?
     """,
   (
      infrared_raw,
      visual,
      oil_leak,
      loading,
      risk,
      confidence,
      transformer_id
    ))
    cur.execute("""
    INSERT INTO transformer_history
     (transformer_id, infrared, visual, oil_leak, loading, risk_level, confidence,inspection_date)
     VALUES (?, ?, ?, ?, ?, ?, ?,datetime('now','localtime'))
    """,
    (
      transformer_id,
      infrared_raw,
      visual,
      oil_leak,
      loading,
      risk,
      confidence
    ))
    
    conn.commit()
    conn.close()

    return render_template(
        "result.html",
        asset_id=transformer_id,
        risk=risk,
        recommendation=get_recommendation(risk),
        confidence=confidence,
        shap_image=shap_image,
        explanation=explanation,
        risk_percent=gauge_percent,
        health_score=health_score,
        priority=priority
    )
#transformer list

@app.route("/transformer_list")
def transformer_list():

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute("SELECT * FROM transformers")

    transformers = cur.fetchall()

    conn.close()

    return render_template(
        "transformer_list.html",
        transformers=transformers
    )
@app.route("/delete_transformer/<int:id>")
def delete_transformer(id):

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute(
        "UPDATE transformers SET deleted=1 WHERE id=?",
        (id,)
    )

    conn.commit()
    conn.close()

    flash("Transformer marked as deleted", "info")

    return redirect("/transformer_list")
@app.route("/delete_pipeline/<int:id>")
def delete_pipeline(id):

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute(
        "UPDATE pipelines SET deleted=1 WHERE id=?",
        (id,)
    )

    conn.commit()
    conn.close()

    flash("Pipeline marked as deleted", "info")

    return redirect("/pipeline_list")

def send_alert_email(asset_id, risk, confidence, role):

    sender_email = "maintenex2026@gmail.com"
    app_password = "enzjfvuxscgrfzwg"

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    # get users based on role
    cur.execute("SELECT email FROM users WHERE role=?", (role,))
    receivers = cur.fetchall()

    conn.close()

    subject = f"⚠ MainteneX Alert: {asset_id} High Risk"

    body = f"""
  MainteneX Predictive Maintenance Alert
  Asset ID: {asset_id}
  Risk Level: {risk}
  Model Confidence: {confidence} %
  Immediate inspection is recommended.
  """

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = sender_email

    server = smtplib.SMTP("smtp.gmail.com", 587)
    server.starttls()

    server.login(sender_email, app_password)

    for r in receivers:
        server.sendmail(sender_email, r[0], msg.as_string())

    server.quit()
#DATABASE
import sqlite3

def init_db():
    conn = sqlite3.connect("users.db")
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        email TEXT UNIQUE,
        password TEXT,
        role TEXT,
        status TEXT DEFAULT 'pending'
    )
    """)
     # Transformers table (assets added by engineers)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS transformers(
     id INTEGER PRIMARY KEY AUTOINCREMENT,
     transformer_id TEXT UNIQUE,
     age INTEGER,
     rated_capacity REAL,
     last_maintenance DATE,
     created_by TEXT,
     created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
     infrared REAL,
     visual INTEGER,
     oil_leak INTEGER,
     loading REAL,

     risk_level TEXT,
     confidence REAL,
 
     
     last_inspection TIMESTAMP,
     last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
     deleted INTEGER DEFAULT 0
    )
    """)
    
    cur.execute("""
    CREATE TABLE IF NOT EXISTS transformer_history(
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      transformer_id TEXT,
      infrared REAL,
      visual INTEGER,
      oil_leak INTEGER,
      loading REAL,
      risk_level TEXT,
      confidence REAL,
      inspection_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    

    cur.execute("""
    CREATE TABLE IF NOT EXISTS pipelines(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        pipeline_id TEXT UNIQUE,
        pipe_size REAL,
       thickness REAL,
       material INTEGER,
       grade INTEGER,
       pressure REAL,
       temperature REAL,
       corrosion REAL,
       thickness_loss REAL,
       material_loss REAL,
       time_years REAL,
      condition INTEGER,
      risk_level TEXT,
      confidence REAL,
      last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        deleted INTEGER DEFAULT 0
    )
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS pipeline_history(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pipeline_id TEXT,
    pressure REAL,
    temperature REAL,
    corrosion REAL,
    thickness_loss REAL,
    material_loss REAL,
    time_years REAL,
    condition INTEGER,
    risk_level TEXT,
    confidence REAL,
    inspection_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")

    conn.commit()
    conn.close()

    print("Database created successfully")
    
if __name__ == "__main__":
    init_db()
    app.run(debug=True)

    
