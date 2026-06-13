import os
import sys
import time
import pickle
import shutil
import sqlite3
import threading
from datetime import datetime, timedelta
from io import BytesIO

from flask import (
    Flask, session, redirect, url_for, render_template, 
    request, jsonify, Response, flash, send_file
)
from werkzeug.security import generate_password_hash, check_password_hash
import cv2
import numpy as np
import pandas as pd
import face_recognition

# ReportLab imports for robust PDF generation
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

app = Flask(__name__)
app.secret_key = "smart_attendance_super_secret_session_encryption_key"

DB_PATH = os.path.join("database", "attendance.db")
MODEL_PATH = os.path.join("models", "face_model.pkl")
DATASET_PATH = os.path.join("dataset", "student_images")

# Ensure required directories exist on app launch
for folder in [os.path.dirname(DB_PATH), DATASET_PATH, os.path.dirname(MODEL_PATH), 
               os.path.join("static", "css"), os.path.join("static", "js"), 
               os.path.join("static", "images"), os.path.join("static", "uploads")]:
    os.makedirs(folder, exist_ok=True)


# ==========================================
# DATABASE HELPER METHODS
# ==========================================

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes schema and seeds default administrative user credentials."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # 1. Students Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE NOT NULL,
            student_name TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # 2. Attendance Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            student_name TEXT NOT NULL,
            day TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            UNIQUE(student_id, date)
        )
    """)
    
    # 3. Admin Credentials Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS admin_credentials (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL
        )
    """)
    
    # Seed default credentials if table is empty
    cursor.execute("SELECT COUNT(*) FROM admin_credentials")
    if cursor.fetchone()[0] == 0:
        hashed = generate_password_hash("admin123")
        cursor.execute("INSERT INTO admin_credentials (username, password_hash) VALUES (?, ?)", ("admin", hashed))
        
    conn.commit()
    conn.close()

# Initialize DB on import
init_db()


# ==========================================
# WEBCAM LOCK & THREAD-SAFE STREAMING MANAGER
# ==========================================

class CameraStreamManager:
    def __init__(self):
        self.camera = None
        self.lock = threading.Lock()
        self.should_stop = False
        self.active_session = None  # Tracks 'capture' or 'attendance'

    def get_camera(self, session_type):
        with self.lock:
            # If camera is open under a different session type, release it first
            if self.camera is not None and self.active_session != session_type:
                self.should_stop = True
                if self.camera.isOpened():
                    self.camera.release()
                self.camera = None
                time.sleep(0.3)
                
            if self.camera is None or not self.camera.isOpened():
                if sys.platform.startswith('win'):
                    self.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                else:
                    self.camera = cv2.VideoCapture(0)
                
                self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                
            self.should_stop = False
            self.active_session = session_type
            return self.camera

    def release_camera(self):
        with self.lock:
            self.should_stop = True
            if self.camera is not None:
                if self.camera.isOpened():
                    self.camera.release()
                self.camera = None
            self.active_session = None

camera_manager = CameraStreamManager()


# ==========================================
# AUTHENTICATION ROUTING MIDDLEWARE
# ==========================================

def is_logged_in():
    return "logged_in" in session

def login_required(f):
    """Decorator to protect administrative routes."""
    from functools import wraps
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not is_logged_in():
            flash("Please authenticate to access the Admin Panel.", "error")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function


# ==========================================
# MAIN APP WEB PORTAL ROUTES
# ==========================================

@app.route("/login", methods=["GET", "POST"])
def login():
    if is_logged_in():
        return redirect(url_for("dashboard"))
        
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        
        conn = get_db_connection()
        user = conn.execute("SELECT * FROM admin_credentials WHERE username = ?", (username,)).fetchone()
        conn.close()
        
        if user and check_password_hash(user["password_hash"], password):
            session["logged_in"] = True
            session["username"] = username
            flash("Welcome back! Authentication successful.", "success")
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid credentials. Please verify your administrative login.", "error")
            
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    camera_manager.release_camera()
    flash("Session terminated. Successfully logged out.", "success")
    return redirect(url_for("login"))

@app.route("/")
@login_required
def dashboard():
    conn = get_db_connection()
    
    # 1. Total registered students count
    total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    
    # 2. Present students today
    today_date = datetime.now().strftime("%Y-%m-%d")
    present_today = conn.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (today_date,)).fetchone()[0]
    
    # 3. Monthly sign-ins count
    this_month = datetime.now().strftime("%Y-%m-") + "%"  # 'YYYY-MM-%' matching format
    attendance_month = conn.execute("SELECT COUNT(*) FROM attendance WHERE date LIKE ?", (this_month,)).fetchone()[0]
    
    # 4. Registered face directories count
    registered_faces = 0
    if os.path.exists(DATASET_PATH):
        registered_faces = len([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
        
    # Calculate stats
    absent_today = max(0, total_students - present_today)
    attendance_rate = round((present_today / total_students * 100), 1) if total_students > 0 else 0.0
    
    stats = {
        "total_students": total_students,
        "registered_faces": registered_faces,
        "present_today": present_today,
        "absent_today": absent_today,
        "attendance_month": attendance_month,
        "attendance_rate": attendance_rate
    }
    
    # Fetch recent sign-ins
    recent_attendance = conn.execute(
        "SELECT student_id, student_name, time FROM attendance WHERE date = ? ORDER BY id DESC LIMIT 5",
        (today_date,)
    ).fetchall()
    
    conn.close()
    
    return render_template(
        "dashboard.html", 
        active_page="dashboard", 
        stats=stats, 
        recent_attendance=recent_attendance
    )

@app.route("/register")
@login_required
def register_student_page():
    return render_template("register.html", active_page="register")

@app.route("/students")
@login_required
def students_page():
    search_query = request.args.get("search", "").strip()
    page = request.args.get("page", 1, type=int)
    per_page = 10
    offset = (page - 1) * per_page
    
    conn = get_db_connection()
    
    if search_query:
        # Search filter applied
        students_raw = conn.execute(
            "SELECT * FROM students WHERE student_id LIKE ? OR student_name LIKE ? ORDER BY id DESC LIMIT ? OFFSET ?",
            (f"%{search_query}%", f"%{search_query}%", per_page, offset)
        ).fetchall()
        
        total_records = conn.execute(
            "SELECT COUNT(*) FROM students WHERE student_id LIKE ? OR student_name LIKE ?",
            (f"%{search_query}%", f"%{search_query}%")
        ).fetchone()[0]
    else:
        # Standard query
        students_raw = conn.execute(
            "SELECT * FROM students ORDER BY id DESC LIMIT ? OFFSET ?",
            (per_page, offset)
        ).fetchall()
        
        total_records = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        
    total_pages = (total_records + per_page - 1) // per_page
    
    # Enrich students records with image dataset counts
    students = []
    for s in students_raw:
        s_dir = os.path.join(DATASET_PATH, f"{s['student_id']}_{s['student_name']}")
        img_count = 0
        if os.path.exists(s_dir):
            img_count = len([f for f in os.listdir(s_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            
        students.append({
            "student_id": s["student_id"],
            "student_name": s["student_name"],
            "total_images": img_count,
            "created_at": s["created_at"]
        })
        
    conn.close()
    
    return render_template(
        "students.html", 
        active_page="students", 
        students=students, 
        search_query=search_query, 
        current_page=page, 
        total_pages=total_pages
    )

@app.route("/attendance")
@login_required
def attendance_page():
    search_query = request.args.get("search", "").strip()
    date_filter = request.args.get("date", "").strip()
    page = request.args.get("page", 1, type=int)
    per_page = 15
    offset = (page - 1) * per_page
    
    conn = get_db_connection()
    
    # Build dynamic filter parameters
    query = "SELECT * FROM attendance WHERE 1=1"
    count_query = "SELECT COUNT(*) FROM attendance WHERE 1=1"
    params = []
    
    if search_query:
        query += " AND (student_id LIKE ? OR student_name LIKE ?)"
        count_query += " AND (student_id LIKE ? OR student_name LIKE ?)"
        params.extend([f"%{search_query}%", f"%{search_query}%"])
        
    if date_filter:
        query += " AND date = ?"
        count_query += " AND date = ?"
        params.append(date_filter)
        
    query += " ORDER BY date DESC, time DESC LIMIT ? OFFSET ?"
    count_params = params.copy()
    params.extend([per_page, offset])
    
    attendance_records = conn.execute(query, params).fetchall()
    total_records = conn.execute(count_query, count_params).fetchone()[0]
    total_pages = (total_records + per_page - 1) // per_page
    
    conn.close()
    
    return render_template(
        "attendance.html",
        active_page="attendance",
        attendance_records=attendance_records,
        search_query=search_query,
        date_filter=date_filter,
        current_page=page,
        total_pages=total_pages
    )

@app.route("/reports")
@login_required
def reports_page():
    conn = get_db_connection()
    
    # Fetch KPIs
    total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    today_date = datetime.now().strftime("%Y-%m-%d")
    present_today = conn.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (today_date,)).fetchone()[0]
    absent_today = max(0, total_students - present_today)
    attendance_rate = round((present_today / total_students * 100), 1) if total_students > 0 else 0.0
    
    # Fetch Database disk size details
    db_size_kb = 0
    if os.path.exists(DB_PATH):
        db_size_kb = round(os.path.getsize(DB_PATH) / 1024, 1)
        
    # Stats packaging
    stats = {
        "total_students": total_students,
        "present_today": present_today,
        "absent_today": absent_today,
        "attendance_rate": attendance_rate
    }
    
    # Leaderboard: Most Active Students (Top 5 sign-ins)
    leaderboard = conn.execute(
        "SELECT student_id, student_name, COUNT(*) as logs_count FROM attendance "
        "GROUP BY student_id ORDER BY logs_count DESC LIMIT 5"
    ).fetchall()
    
    # Generate Chart Data
    # 1. Last 7 Days Daily Sign-in counts
    days_data = []
    days_labels = []
    for i in range(6, -1, -1):
        target_date = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
        day_label = (datetime.now() - timedelta(days=i)).strftime("%a")
        
        count = conn.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (target_date,)).fetchone()[0]
        days_data.append(count)
        days_labels.append(day_label)
        
    # 2. Curving line points: Weekly aggregate curves
    weekly_labels = ["Week 1", "Week 2", "Week 3", "Week 4"]
    weekly_data = []
    for w in range(4):
        start_w = (datetime.now() - timedelta(days=(4-w)*7)).strftime("%Y-%m-%d")
        end_w = (datetime.now() - timedelta(days=(3-w)*7)).strftime("%Y-%m-%d")
        count = conn.execute("SELECT COUNT(*) FROM attendance WHERE date >= ? AND date <= ?", (start_w, end_w)).fetchone()[0]
        weekly_data.append(count)
        
    conn.close()
    
    chart_data = {
        "bar_labels": days_labels,
        "bar_data": days_data,
        "line_labels": weekly_labels,
        "line_data": weekly_data,
        "pie_data": [present_today, absent_today]
    }
    
    return render_template(
        "reports.html",
        active_page="reports",
        stats=stats,
        leaderboard=leaderboard,
        chart_data=chart_data,
        db_size_kb=db_size_kb,
        enumerate=enumerate
    )

@app.route("/settings")
@login_required
def settings_page():
    conn = get_db_connection()
    total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    conn.close()
    
    registered_faces = 0
    if os.path.exists(DATASET_PATH):
        registered_faces = len([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
        
    stats = {
        "total_students": total_students,
        "registered_faces": registered_faces
    }
    return render_template("settings.html", active_page="settings", stats=stats)


# ==========================================
# STUDENT OPERATIONS REST CRUD API
# ==========================================

@app.route("/api/register_student", methods=["POST"])
@login_required
def register_student_api():
    student_id = request.form.get("student_id", "").strip().upper()
    student_name = request.form.get("student_name", "").strip()
    
    if not student_id or not student_name:
        return jsonify({"success": False, "message": "All fields are required."}), 400
        
    # Check if student ID already registered
    conn = get_db_connection()
    exists = conn.execute("SELECT * FROM students WHERE student_id = ?", (student_id,)).fetchone()
    if exists:
        conn.close()
        return jsonify({"success": False, "message": f"Student ID '{student_id}' is already registered."}), 409
        
    try:
        conn.execute(
            "INSERT INTO students (student_id, student_name) VALUES (?, ?)",
            (student_id, student_name)
        )
        conn.commit()
        conn.close()
        
        # Create dataset directory automatically
        student_folder = os.path.join(DATASET_PATH, f"{student_id}_{student_name}")
        os.makedirs(student_folder, exist_ok=True)
        
        return jsonify({
            "success": True, 
            "message": "Student detail saved in database. Initializing biometric capture modal...",
            "student_id": student_id,
            "student_name": student_name
        })
    except Exception as e:
        conn.close()
        return jsonify({"success": False, "message": f"Database insertion failed: {str(e)}"}), 500

@app.route("/students/dataset/<student_id>")
@login_required
def get_student_dataset(student_id):
    """Scans and retrieves absolute URLs to student photos for dashboard modal preview."""
    conn = get_db_connection()
    student = conn.execute("SELECT * FROM students WHERE student_id = ?", (student_id,)).fetchone()
    conn.close()
    
    if not student:
        return jsonify({"success": False, "message": "Student not found."}), 404
        
    student_dir = os.path.join(DATASET_PATH, f"{student_id}_{student['student_name']}")
    if not os.path.exists(student_dir):
        return jsonify({"success": True, "images": []})
        
    images = []
    for f in os.listdir(student_dir):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            # Relativize static URL path for templating
            url_path = f"/static/dataset_images/{student_id}_{student['student_name']}/{f}"
            images.append(url_path)
            
    return jsonify({"success": True, "images": images})

# Flask route fallback to serve dataset folder directly (since it is outside standard static/)
@app.route("/static/dataset_images/<folder>/<filename>")
@login_required
def serve_dataset_image(folder, filename):
    return send_file(os.path.join(DATASET_PATH, folder, filename))

@app.route("/students/edit/<student_id>", methods=["POST"])
@login_required
def edit_student(student_id):
    new_name = request.form.get("student_name", "").strip()
    if not new_name:
        return jsonify({"success": False, "message": "Name field cannot be blank."}), 400
        
    conn = get_db_connection()
    student = conn.execute("SELECT * FROM students WHERE student_id = ?", (student_id,)).fetchone()
    
    if not student:
        conn.close()
        return jsonify({"success": False, "message": "Record not found."}), 404
        
    old_name = student["student_name"]
    
    try:
        # Update students table
        conn.execute("UPDATE students SET student_name = ? WHERE student_id = ?", (new_name, student_id))
        # Update attendance logs
        conn.execute("UPDATE attendance SET student_name = ? WHERE student_id = ?", (new_name, student_id))
        conn.commit()
        
        # Rename dataset folders if they exist
        old_folder = os.path.join(DATASET_PATH, f"{student_id}_{old_name}")
        new_folder = os.path.join(DATASET_PATH, f"{student_id}_{new_name}")
        
        if os.path.exists(old_folder) and not os.path.exists(new_folder):
            os.rename(old_folder, new_folder)
        elif not os.path.exists(new_folder):
            os.makedirs(new_folder, exist_ok=True)
            
        conn.close()
        return jsonify({"success": True, "message": f"Successfully updated student profile to '{new_name}'."})
    except Exception as e:
        conn.close()
        return jsonify({"success": False, "message": f"Update failed: {str(e)}"}), 500

@app.route("/students/delete/<student_id>", methods=["POST"])
@login_required
def delete_student(student_id):
    conn = get_db_connection()
    student = conn.execute("SELECT * FROM students WHERE student_id = ?", (student_id,)).fetchone()
    
    if not student:
        conn.close()
        return jsonify({"success": False, "message": "Record not found."}), 404
        
    student_name = student["student_name"]
    
    try:
        # Delete from Students table
        conn.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
        # Delete from Attendance table
        conn.execute("DELETE FROM attendance WHERE student_id = ?", (student_id,))
        conn.commit()
        conn.close()
        
        # Delete captured image dataset directories
        folder = os.path.join(DATASET_PATH, f"{student_id}_{student_name}")
        if os.path.exists(folder):
            shutil.rmtree(folder)
            
        return jsonify({"success": True, "message": f"Successfully deleted {student_name} and all related logs/images."})
    except Exception as e:
        conn.close()
        return jsonify({"success": False, "message": f"Deletion failed: {str(e)}"}), 500


# ==========================================
# ATTENDANCE OPERATIONS REST CRUD API
# ==========================================

@app.route("/attendance/today_live_logs")
@login_required
def get_today_live_logs():
    """Endpoint polled by Frontend table to render live matches instant logs overlay."""
    today_date = datetime.now().strftime("%Y-%m-%d")
    conn = get_db_connection()
    logs = conn.execute(
        "SELECT student_id, student_name, time FROM attendance WHERE date = ? ORDER BY id DESC LIMIT 10",
        (today_date,)
    ).fetchall()
    conn.close()
    
    return jsonify({
        "success": True,
        "logs": [dict(r) for r in logs]
    })

@app.route("/attendance/edit/<id>", methods=["POST"])
@login_required
def edit_attendance(id):
    date = request.form.get("date", "").strip()
    time_val = request.form.get("time", "").strip()
    
    if not date or not time_val:
        return jsonify({"success": False, "message": "All input fields are required."}), 400
        
    # Get week day from updated date
    try:
        parsed_dt = datetime.strptime(date, "%Y-%m-%d")
        day = parsed_dt.strftime("%A")
    except Exception:
        return jsonify({"success": False, "message": "Invalid date format."}), 400
        
    conn = get_db_connection()
    try:
        conn.execute(
            "UPDATE attendance SET date = ?, time = ?, day = ? WHERE id = ?",
            (date, time_val, day, id)
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "Attendance record updated successfully."})
    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({"success": False, "message": "Duplicate logs error. Student already signed-in on this date."}), 409
    except Exception as e:
        conn.close()
        return jsonify({"success": False, "message": f"Database update error: {str(e)}"}), 500

@app.route("/attendance/delete/<id>", methods=["POST"])
@login_required
def delete_attendance(id):
    conn = get_db_connection()
    try:
        conn.execute("DELETE FROM attendance WHERE id = ?", (id,))
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "Attendance record deleted."})
    except Exception as e:
        conn.close()
        return jsonify({"success": False, "message": f"Database delete error: {str(e)}"}), 500

@app.route("/attendance/delete_selected", methods=["POST"])
@login_required
def delete_selected_attendance():
    data = request.get_json()
    if not data or "ids" not in data or not data["ids"]:
        return jsonify({"success": False, "message": "No rows selected."}), 400
        
    conn = get_db_connection()
    try:
        placeholders = ",".join(["?"] * len(data["ids"]))
        conn.execute(f"DELETE FROM attendance WHERE id IN ({placeholders})", data["ids"])
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": f"Successfully deleted {len(data['ids'])} selected records."})
    except Exception as e:
        conn.close()
        return jsonify({"success": False, "message": f"Bulk deletion failed: {str(e)}"}), 500

@app.route("/attendance/delete_all", methods=["POST"])
@login_required
def delete_all_attendance():
    conn = get_db_connection()
    try:
        conn.execute("DELETE FROM attendance")
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "All historical logs successfully deleted."})
    except Exception as e:
        conn.close()
        return jsonify({"success": False, "message": f"Purge error: {str(e)}"}), 500


# ==========================================
# SYSTEM SETTINGS OPERATIONS
# ==========================================

@app.route("/settings/update_credentials", methods=["POST"])
@login_required
def update_credentials():
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    
    if not username or not password:
        flash("Username and password fields are required.", "error")
        return redirect(url_for("settings_page"))
        
    hashed = generate_password_hash(password)
    
    conn = get_db_connection()
    try:
        # Clear previous administrative credentials and save new
        conn.execute("DELETE FROM admin_credentials")
        conn.execute("INSERT INTO admin_credentials (username, password_hash) VALUES (?, ?)", (username, hashed))
        conn.commit()
        
        # Reset session
        session["username"] = username
        flash("Administrative credentials successfully updated.", "success")
    except Exception as e:
        flash(f"Settings update error: {str(e)}", "error")
    finally:
        conn.close()
        
    return redirect(url_for("settings_page"))

@app.route("/settings/reset_model", methods=["POST"])
@login_required
def reset_model_api():
    if os.path.exists(MODEL_PATH):
        try:
            os.remove(MODEL_PATH)
            return jsonify({"success": True, "message": "Trained face recognition model deleted from disk."})
        except Exception as e:
            return jsonify({"success": False, "message": f"Failed to delete model: {str(e)}"}), 500
    return jsonify({"success": False, "message": "No trained model file exists."}), 404

@app.route("/settings/clear_datasets", methods=["POST"])
@login_required
def clear_datasets_api():
    if os.path.exists(DATASET_PATH):
        try:
            shutil.rmtree(DATASET_PATH)
            os.makedirs(DATASET_PATH, exist_ok=True)
            return jsonify({"success": True, "message": "Successfully purged all student face folders from disk."})
        except Exception as e:
            return jsonify({"success": False, "message": f"Purge failed: {str(e)}"}), 500
    return jsonify({"success": False, "message": "Dataset folder not found."}), 404


# ==========================================
# WEBCAM GENERATORS & ROUTING STREAMS
# ==========================================

@app.route("/stop_camera")
@login_required
def stop_camera():
    camera_manager.release_camera()
    return jsonify({"success": True, "message": "Camera hardware released."})

def generate_capture_frames(student_id, student_name):
    """
    Generates video frames, performs fast Haar face detections, 
    and saves images to dataset for 5 seconds.
    """
    cam = camera_manager.get_camera('capture')
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    student_dir = os.path.join(DATASET_PATH, f"{student_id}_{student_name}")
    
    start_time = time.time()
    duration = 5.0
    count = 0
    max_images = 30
    
    while True:
        if camera_manager.should_stop or (time.time() - start_time) > duration or count >= max_images:
            break
            
        ret, frame = cam.read()
        if not ret:
            break
            
        # Face detection in grayscale (faster)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))
        
        display_frame = frame.copy()
        
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Save raw frame
            img_path = os.path.join(student_dir, f"{student_id}_{student_name}_{count}.jpg")
            cv2.imwrite(img_path, frame)
            count += 1
            time.sleep(0.12)  # Throttle to scatter captures across 5 seconds
            
        # Draw status info inside streamed frame
        status_text = f"Mapped: {count}/{max_images} | Time: {max(0.0, duration - (time.time() - start_time)):.1f}s"
        cv2.putText(display_frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        ret, jpeg = cv2.imencode('.jpg', display_frame)
        if not ret:
            continue
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')
               
    camera_manager.release_camera()

@app.route("/capture_feed/<student_id>/<student_name>")
@login_required
def capture_feed(student_id, student_name):
    return Response(
        generate_capture_frames(student_id, student_name),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

def generate_attendance_frames():
    """
    Real-time face recognition generator.
    Processes alternate frames, loads pickle models, maps coordinates and matches encodings.
    Marks SQLite attendance once per day on a match.
    """
    # 1. Initialize DB and Encodings
    if not os.path.exists(MODEL_PATH):
        # Return blank camera output with missing model error overlay
        cam = camera_manager.get_camera('attendance')
        while True:
            if camera_manager.should_stop: break
            ret, frame = cam.read()
            if not ret: break
            cv2.putText(frame, "ERROR: Face model file not found in models/", (20, 240), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            ret, jpeg = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')
            time.sleep(0.1)
        camera_manager.release_camera()
        return

    with open(MODEL_PATH, "rb") as f:
        model_data = pickle.load(f)
        
    known_encodings = model_data["encodings"]
    known_names = model_data["names"]
    known_ids = model_data["ids"]
    
    cam = camera_manager.get_camera('attendance')
    process_this_frame = True
    
    # Track localized sign-in updates
    last_checked = {}
    
    while True:
        if camera_manager.should_stop:
            break
            
        ret, frame = cam.read()
        if not ret:
            break
            
        display_frame = frame.copy()
        
        # Scaling frame size down (1/4) for optimized model performance
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        face_locations = []
        face_names = []
        face_ids = []
        
        if process_this_frame:
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            
            for face_encoding in face_encodings:
                matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.5)
                name = "Unknown"
                student_id = None
                
                # Check smallest distance matching metrics
                face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                if len(face_distances) > 0:
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index]:
                        name = known_names[best_match_index]
                        student_id = known_ids[best_match_index]
                        
                        # Throttle DB insertions inside session loop
                        now = datetime.now()
                        if student_id not in last_checked or (now - last_checked[student_id]).total_seconds() > 60:
                            # Log to DB (handles uniqueness inside SQL exception blocks)
                            # Import the marker method from script
                            from mark_attendance import mark_student_attendance
                            mark_student_attendance(student_id, name)
                            last_checked[student_id] = now
                            
                face_names.append(name)
                face_ids.append(student_id)
                
        process_this_frame = not process_this_frame
        
        # Draw bounding overlays
        for (top, right, bottom, left), name, s_id in zip(face_locations, face_names, face_ids):
            # Scale coordinates back up by 4
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4
            
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(display_frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(display_frame, (left, bottom - 30), (right, bottom), color, cv2.FILLED)
            
            text = f"{name} ({s_id})" if s_id else name
            cv2.putText(display_frame, text, (left + 6, bottom - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
        ret, jpeg = cv2.imencode('.jpg', display_frame)
        if not ret:
            continue
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')
               
    camera_manager.release_camera()

@app.route("/mark_attendance_feed")
@login_required
def mark_attendance_feed():
    return Response(
        generate_attendance_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ==========================================
# TRAINING MODEL API
# ==========================================

@app.route("/api/train_model", methods=["POST"])
@login_required
def train_model_api():
    """Invokes core neural training method from train_model.py."""
    camera_manager.release_camera() # clear webcam first
    from train_model import train_model
    
    result = train_model(DATASET_PATH, MODEL_PATH)
    return jsonify(result)


# ==========================================
# EXPORT AND LEDGER GENERATIONS
# ==========================================

@app.route("/export/csv")
@login_required
def export_csv():
    conn = get_db_connection()
    df = pd.read_sql_query("SELECT id, student_id, student_name, day, date, time FROM attendance ORDER BY date DESC, time DESC", conn)
    conn.close()
    
    buffer = BytesIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)
    
    return send_file(
        buffer,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"Attendance_Ledger_{datetime.now().strftime('%Y%m%d')}.csv"
    )

@app.route("/export/excel")
@login_required
def export_excel():
    conn = get_db_connection()
    df = pd.read_sql_query("SELECT id, student_id, student_name, day, date, time FROM attendance ORDER BY date DESC, time DESC", conn)
    conn.close()
    
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name="Attendance Logs", index=False)
    buffer.seek(0)
    
    return send_file(
        buffer,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=f"Attendance_Ledger_{datetime.now().strftime('%Y%m%d')}.xlsx"
    )

@app.route("/export/pdf")
@login_required
def export_pdf():
    conn = get_db_connection()
    records = conn.execute("SELECT student_id, student_name, day, date, time FROM attendance ORDER BY date DESC, time DESC").fetchall()
    conn.close()
    
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    story = []
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=20,
        spaceAfter=15,
        textColor=colors.HexColor('#0f172a')
    )
    
    meta_style = ParagraphStyle(
        'Meta',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        spaceAfter=25,
        textColor=colors.HexColor('#64748b')
    )
    
    # Document Header
    story.append(Paragraph("Smart Attendance Management System", title_style))
    story.append(Paragraph(f"Official Sign-in Ledger generated on {datetime.now().strftime('%A, %d %B %Y | %H:%M:%S')}", meta_style))
    story.append(Spacer(1, 10))
    
    # Table Matrix
    data = [["Student ID", "Student Name", "Day", "Date", "Sign-in Time"]]
    for r in records:
        data.append([r["student_id"], r["student_name"], r["day"], r["date"], r["time"]])
        
    table = Table(data, colWidths=[100, 180, 80, 90, 90])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f172a')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0,0), (-1,0), 8),
        ('TOPPADDING', (0,0), (-1,0), 8),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f8fafc'), colors.white]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,0), (-1,-1), 9),
        ('TOPPADDING', (0,1), (-1,-1), 6),
        ('BOTTOMPADDING', (0,1), (-1,-1), 6),
    ]))
    
    story.append(table)
    doc.build(story)
    
    buffer.seek(0)
    return send_file(
        buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"Attendance_Ledger_{datetime.now().strftime('%Y%m%d')}.pdf"
    )


# ==========================================
# DATABASE BACKUP & RESTORATION
# ==========================================

@app.route("/backup/download")
@login_required
def backup_download():
    """Downloads the current live SQLite instance file directly."""
    camera_manager.release_camera() # clear any lock before copying
    if os.path.exists(DB_PATH):
        return send_file(
            DB_PATH,
            as_attachment=True,
            download_name=f"attendance_db_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
        )
    else:
        flash("System database file not found.", "error")
        return redirect(url_for("settings_page"))

@app.route("/backup/restore", methods=["POST"])
@login_required
def backup_restore():
    """Restores database by replacing the current SQLite instance."""
    if "backup_file" not in request.files:
        flash("No backup file submitted.", "error")
        return redirect(url_for("settings_page"))
        
    file = request.files["backup_file"]
    if file.filename == "":
        flash("No file selected.", "error")
        return redirect(url_for("settings_page"))
        
    if not file.filename.endswith(".db"):
        flash("Invalid file type. Database backups must be standard SQLite .db files.", "error")
        return redirect(url_for("settings_page"))
        
    try:
        camera_manager.release_camera() # release webcam before lock changes
        
        # Save temp file first and validate SQLite connection
        temp_path = DB_PATH + ".tmp"
        file.save(temp_path)
        
        # Validate connection
        test_conn = sqlite3.connect(temp_path)
        test_conn.execute("SELECT count(*) FROM students")
        test_conn.execute("SELECT count(*) FROM attendance")
        test_conn.close()
        
        # Swap files
        if os.path.exists(DB_PATH):
            os.remove(DB_PATH)
        os.rename(temp_path, DB_PATH)
        
        flash("Database restored successfully. System synchronization is complete.", "success")
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        flash(f"Restoration failed. Invalid database file structure: {str(e)}", "error")
        
    return redirect(url_for("settings_page"))


# ==========================================
# EXECUTOR
# ==========================================

if __name__ == "__main__":
    print("[SYSTEM] Starting Smart Attendance Management System Web Portal...")
    app.run(debug=True, host="127.0.0.1", port=5000)
