from flask import Flask, render_template, request, url_for, redirect, flash, Response, jsonify
import os
import secrets
import cv2
import shutil
import time
import threading
import numpy as np
from deepface import DeepFace
from werkzeug.utils import secure_filename
import concurrent.futures
import queue

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

def calculate_cosine_distance(embedding1, embedding2):
    t = np.array(embedding1)
    c = np.array(embedding2)
    dot = np.dot(t, c)
    norm_t = np.linalg.norm(t)
    norm_c = np.linalg.norm(c)
    if norm_t > 0 and norm_c > 0:
        return 1 - (dot / (norm_t * norm_c))
    return 2.0

def extract_triad_signatures(img_path, model_name):
    """Generates 3 biometric signatures: Original, Flipped, and Contrast-Enhanced (CLAHE)."""
    try:
        with ai_lock:
            # 1. Original
            embeds_o = DeepFace.represent(img_path=img_path, model_name=model_name, detector_backend="yunet", enforce_detection=True, align=True)
            if not embeds_o: return None
            sig_o = embeds_o[0]["embedding"]
            
            # Load image for augmentation
            img = cv2.imread(img_path)
            if img is None: return [sig_o]
            
            # 2. Flipped
            img_f = cv2.flip(img, 1)
            embeds_f = DeepFace.represent(img_path=img_f, model_name=model_name, detector_backend="yunet", enforce_detection=False, align=True)
            sig_f = embeds_f[0]["embedding"] if embeds_f else sig_o
            
            # 3. Forensic CLAHE
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl,a,b))
            img_c = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
            embeds_c = DeepFace.represent(img_path=img_c, model_name=model_name, detector_backend="yunet", enforce_detection=False, align=True)
            sig_c = embeds_c[0]["embedding"] if embeds_c else sig_o
            
            return [sig_o, sig_f, sig_c]
    except Exception as e:
        add_log(f"Warning: Signature extraction failed for {model_name}: {e}")
        return None

# --- PATHS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
FRAMES_FOLDER = os.path.join(BASE_DIR, 'static', 'frames')
CCTV_FOLDER = os.path.join(BASE_DIR, 'cctv_videos')
ALLOWED_VIDEO = ('.mp4', '.avi', '.mov', '.mkv', '.wmv')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FRAMES_FOLDER, exist_ok=True)
os.makedirs(CCTV_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- GLOBAL STATE ---
output_frames = {}
lock = threading.Lock()
logs_lock = threading.Lock()
ai_lock = threading.RLock() # RECURSIVE LOCK to prevent deadlocks in nested AI logic

scanning_state = {
    'active': False,
    'status': 'idle',
    'queue': [],
    'stream_states': {},
    'match_found': False,
    'match_data': None,
    'target_embedding_a': None,
    'target_embedding_f': None,
    'logs': [],
    'total_streams': 0,
    'target_filename': None
}

def add_log(msg):
    with logs_lock:
        timestamp = time.strftime("[%H:%M:%S]")
        scanning_state['logs'].append(f"{timestamp} {msg}")
        if len(scanning_state['logs']) > 50:
            scanning_state['logs'].pop(0)
    print(f"LOG: {msg}")

def sanitize_filenames():
    if not os.path.exists(CCTV_FOLDER): return
    for i, f in enumerate(os.listdir(CCTV_FOLDER)):
        if f.lower().endswith(ALLOWED_VIDEO):
            if any(ord(c) > 127 for c in f) or ' ' in f:
                ext = os.path.splitext(f)[1]
                safe_name = f"cam_{i+1}{ext}"
                try: os.rename(os.path.join(CCTV_FOLDER, f), os.path.join(CCTV_FOLDER, safe_name))
                except: pass

def open_video_capture(path):
    cap = cv2.VideoCapture(path)
    if cap.isOpened():
        ret, _ = cap.read()
        if ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return cap
        cap.release()
    return None

def scan_single_video(video_file, stream_idx, target_emb_a, target_emb_f):
    global scanning_state, output_frames
    
    add_log(f"Initializing CAM-{stream_idx+1}: {video_file}...")
    scanning_state['stream_states'][stream_idx]['status'] = 'scanning'
    
    path = os.path.join(CCTV_FOLDER, video_file)
    cap = open_video_capture(path)
    if not cap:
        add_log(f"CAM-{stream_idx+1}: Failed to open stream.")
        scanning_state['stream_states'][stream_idx]['status'] = 'error'
        return

    add_log(f"CAM-{stream_idx+1}: Active. Running facial feature extraction...")
    frame_count = 0
    try:
        while cap.isOpened() and scanning_state['active'] and not scanning_state['match_found']:
            ret, frame = cap.read()
            if not ret:
                add_log(f"CAM-{stream_idx+1}: End of stream reached without match.")
                scanning_state['stream_states'][stream_idx]['status'] = 'completed'
                break
            
            frame_count += 1
            
            # Process every 10th frame (Optimized for Multi-Stream Stability)
            if frame_count % 10 == 0:
                try:
                    # Resize to 800 for high-precision face detection without stalling CPU
                    h, w = frame.shape[:2]
                    target_w = 800
                    if w > target_w:
                        r = target_w / float(w)
                        dim = (target_w, int(h * r))
                        display_frame = cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)
                    else:
                        display_frame = frame.copy()

                    with ai_lock:
                        # YuNet is the state-of-the-art for fast and accurate small-face detection
                        face_objs = DeepFace.extract_faces(
                            img_path=display_frame,
                            detector_backend='yunet', 
                            enforce_detection=False,
                            align=True
                        )

                    for obj in face_objs:
                        # YuNet confidence check
                        if obj.get('confidence', 1.0) < 0.5:
                            continue
                            
                        area = obj['facial_area']
                        x, y, w, h = area['x'], area['y'], area['w'], area['h']
                        face_aligned = obj['face']
                        
                        if face_aligned.size > 0:
                            with ai_lock:
                                # Standard forensic representation
                                emb_result = DeepFace.represent(
                                    img_path=face_aligned,
                                    model_name="ArcFace", 
                                    detector_backend="skip",
                                    enforce_detection=False,
                                    align=False
                                )
                                curr_emb_a = emb_result[0]["embedding"]
                                # Compare against all 3 triad signatures (Original, Flipped, CLAHE)
                                dists_a = [calculate_cosine_distance(s, curr_emb_a) for s in target_emb_a]
                                dist_a = min(dists_a)
                                
                                # Feedback for the operator
                                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                                cv2.putText(display_frame, f"A:{dist_a:.2f}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)

                                # TIERED VERIFICATION LOGIC
                                # Case 1: Potential Candidate Hit
                                if dist_a < 0.75:
                                    add_log(f"Forensic Hit on CAM-{stream_idx+1}: ArcFace Similarity {dist_a:.2f}...")
                                
                                # Case 2: Deep Auditor Check
                                if dist_a < 0.70:
                                    with ai_lock:
                                        # Cross-verify with Facenet512
                                        emb_result_f = DeepFace.represent(
                                            img_path=face_aligned,
                                            model_name="Facenet512", 
                                            detector_backend="skip",
                                            enforce_detection=False,
                                            align=False
                                        )
                                    curr_emb_f = emb_result_f[0]["embedding"]
                                    dists_f = [calculate_cosine_distance(s, curr_emb_f) for s in target_emb_f]
                                    dist_f = min(dists_f)
                                    
                                    cv2.putText(display_frame, f"F:{dist_f:.2f}", (x, y+h+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,0), 1)

                                    # ENSEMBLE DECISION (Extreme Precision)
                                    # Confirm match IF:
                                    # 1. ArcFace is extremely strong (< 0.55)
                                    # 2. OR Both models agree closely (A < 0.65 AND F < 0.60)
                                    # This avoids the "wrong face" matches.
                                    is_match = (dist_a < 0.55) or (dist_a < 0.65 and dist_f < 0.60)
                                    
                                    if is_match:
                                        # Calculate confidence
                                        confidence = int(((1.0 - dist_a/0.8) + (1.0 - dist_f/0.8)) / 2 * 100)
                                        confidence = max(65, min(99, confidence))
                                        
                                        cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                                        cv2.putText(display_frame, f"MATCH! ({int(confidence)}%)", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                                        
                                        add_log(f"ALERT: Identity Confirmed! Confidence: {int(confidence)}% on CAM-{stream_idx+1}!")
                                        
                                        match_file = f"match_{stream_idx}_{int(time.time())}.jpg"
                                        try:
                                            cv2.imwrite(os.path.join(FRAMES_FOLDER, match_file), display_frame)
                                        except: pass

                                        with lock:
                                            scanning_state['match_data'] = {
                                                'video_file': video_file,
                                                'similarity': f"{int(confidence)}%",
                                                'frame_path': f"static/frames/{match_file}",
                                                'stream_idx': stream_idx
                                            }
                                            scanning_state['stream_states'][stream_idx]['status'] = 'matched'
                                            scanning_state['stream_states'][stream_idx]['confidence'] = int(confidence)
                                            scanning_state['match_found'] = True
                                            scanning_state['status'] = 'match_found'
                                        
                                        with lock:
                                            output_frames[stream_idx] = display_frame.copy()
                                            
                                        time.sleep(2)
                                        return 
                                    else:
                                        # False positive rejection
                                        if dist_a < 0.70:
                                            add_log(f"Candidate Rejected on CAM-{stream_idx+1}: Secondary Model Mismatch (F:{dist_f:.2f})")
                                            # Heartbeat log to show scanning continues
                                            if frame_count % 100 == 0:
                                                add_log(f"CAM-{stream_idx+1}: Scanning in progress...")
                except Exception as e:
                    pass
            else:
                # Resize for display even if not analyzing it
                h, w = frame.shape[:2]
                target_w = 640
                if w > target_w:
                    r = target_w / float(w)
                    dim = (target_w, int(h * r))
                    display_frame = cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)
                else:
                    display_frame = frame.copy()

            with lock:
                output_frames[stream_idx] = display_frame.copy()
            
            time.sleep(0.01)

        cap.release()
        
    except Exception as e:
        add_log(f"CAM-{stream_idx+1}: Error processing video: {e}")
        scanning_state['stream_states'][stream_idx]['status'] = 'error'

# --- MANAGER ---
def scanner_thread_func(target_path):
    global output_frames, scanning_state
    add_log("Launching parallel multi-view analysis across maximum 10 workers...")
    sanitize_filenames()
    
    # 1. Target Embed (Triad Signature Audit)
    try:
        add_log("Target identification Triad Signature extraction (Original, Flipped, CLAHE)...")
        target_emb_a = extract_triad_signatures(target_path, "ArcFace")
        target_emb_f = extract_triad_signatures(target_path, "Facenet512")
        
        if not target_emb_a or not target_emb_f:
            add_log("ERROR: No face detected in target photo. Please use a clearer photo.")
            scanning_state['status'] = 'completed'
            scanning_state['active'] = False
            return
            
        scanning_state['target_embedding_a'] = target_emb_a
        scanning_state['target_embedding_f'] = target_emb_f
    except Exception as e:
        add_log(f"Critical Initialization Failure: {e}")
        scanning_state['status'] = 'error'
        return

    # 2. Setup Nodes
    candidates = [f for f in os.listdir(CCTV_FOLDER) if f.lower().endswith(ALLOWED_VIDEO)]
    video_list = candidates[:10]
    scanning_state['total_streams'] = len(video_list)
    scanning_state['queue'] = video_list
    scanning_state['status'] = 'scanning'
    for i, v in enumerate(video_list):
        scanning_state['stream_states'][i] = {'status': 'scanning', 'confidence': '0%', 'video_file': v}
        with lock:
            blank = np.zeros((360, 640, 3), np.uint8)
            cv2.putText(blank, "WAITING FOR SIGNAL...", (180, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            output_frames[i] = blank

    # 3. Start Producers on threads directly matching faces
    # IMPORTANT: 4 parallel workers is the safe limit for most multi-core CPUs running dual-AI models
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(video_list)) if video_list else 1) as executor:
        futures = {executor.submit(scan_single_video, v, i, target_emb_a, target_emb_f): i for i, v in enumerate(video_list)}
        concurrent.futures.wait(futures)

    if not scanning_state['match_found']:
        scanning_state['status'] = 'completed'
    add_log("Parallel operation summary finalized.")

# --- ROUTES ---

@app.route('/')
def home():
    sanitize_filenames()
    vids = []
    try: vids = [f for f in os.listdir(CCTV_FOLDER) if f.lower().endswith(ALLOWED_VIDEO)]
    except: pass
    return render_template('index.html', video_count=len(vids))

@app.route('/upload', methods=['POST'])
def upload():
    f = request.files.get('child_photo')
    if not f: return redirect(url_for('home'))
    filename = f"target_{int(time.time())}.png"
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    f.save(path)
    
    global scanning_state, output_frames
    output_frames = {}

    scanning_state = {
        'active': True,
        'status': 'initializing',
        'queue': [],
        'stream_states': {},
        'match_found': False,
        'match_data': None,
        'target_embedding': None,
        'target_filename': filename,
        'logs': [],
        'total_streams': 0
    }
    threading.Thread(target=scanner_thread_func, args=(path,), daemon=True).start()
    return redirect(url_for('scan_page'))

@app.route('/scan')
def scan_page(): return render_template('scanning.html')

@app.route('/video_feed/<int:stream_id>')
def video_feed(stream_id): return Response(generate_stream(stream_id), mimetype='multipart/x-mixed-replace; boundary=frame')

def generate_stream(stream_id):
    global output_frames, lock
    while True:
        with lock:
            if stream_id not in output_frames:
                blank = np.zeros((360, 640, 3), np.uint8)
                cv2.putText(blank, "SYSTEM CONNECTING...", (180, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (56, 189, 248), 2)
                _, encodedImage = cv2.imencode(".jpg", blank)
            else:
                (flag, encodedImage) = cv2.imencode(".jpg", output_frames[stream_id])
                if not flag: continue
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + encodedImage.tobytes() + b'\r\n')
        time.sleep(0.04)

@app.route('/check_status')
def check_status():
    return jsonify({
        'status': scanning_state['status'],
        'logs': scanning_state['logs'],
        'total_streams': scanning_state['total_streams'],
        'stream_states': scanning_state['stream_states'],
        'match_found': scanning_state['match_found']
    })

@app.route('/result')
def result():
    if not scanning_state['match_found'] and scanning_state['status'] != 'completed': return redirect(url_for('home'))
    data = scanning_state.get('match_data') or {}
    target_url = url_for('static', filename='uploads/' + (scanning_state.get('target_filename') or 'default.png'))
    return render_template('result.html', match_found=scanning_state['match_found'], video_name=data.get('video_file', 'Active Stream'),
        target_image_url=target_url, matched_frame_url=data.get('frame_path', ''), confidence_score=data.get('similarity', '0%').replace('%', ''),
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))

if __name__ == '__main__':
    app.run(debug=True, port=5000, threaded=True, use_reloader=False)
