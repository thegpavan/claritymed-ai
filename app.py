from flask import (Flask, render_template, request, jsonify,
                   session, redirect, url_for, send_file, abort)
from flask_bcrypt import Bcrypt
from database.db import (get_user_by_username, get_user_by_id,
                         create_user, save_scan, get_user_scans,
                         get_hospitals, get_scan_by_report_id)
from modules.skin_detection import predict_skin
from modules.oral_detection import predict_oral
from modules.eye_detection import predict_eye
from modules.hospital_recommender import recommend_hospitals
from modules.report_generator import generate_pdf
from modules.gradcam import generate_gradcam_for_module
from modules.image_analyzer import validate_image_quality
from modules.cnn_predictor import is_cnn_available
from config import Config
import time, uuid, io, logging, re

# ── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)

# ── App init ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config.from_object(Config)
bcrypt = Bcrypt(app)

# ── Rate limiting (optional — install flask-limiter if needed) ───────────────
try:
    from flask_limiter import Limiter
    from flask_limiter.util import get_remote_address
    limiter = Limiter(
        get_remote_address,
        app=app,
        default_limits=[],
        storage_uri="memory://",
    )
    _LIMITER_AVAILABLE = True
    logger.info("Rate limiter enabled.")
except ImportError:
    limiter = None
    _LIMITER_AVAILABLE = False
    logger.warning("flask-limiter not installed — rate limiting disabled. "
                   "Run: pip install flask-limiter")

# ── Helpers ───────────────────────────────────────────────────────────────────
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
EMAIL_RE = re.compile(r'^[^@\s]+@[^@\s]+\.[^@\s]+$')


def generate_report_id() -> str:
    """UUID-based report ID — effectively no collision risk."""
    return 'CMR-' + uuid.uuid4().hex[:8].upper()


def allowed_file(filename: str) -> bool:
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


def _apply_rate_limit(limit_string: str):
    """Decorator factory — applies rate limit only if limiter is available."""
    def decorator(f):
        if _LIMITER_AVAILABLE and limiter:
            return limiter.limit(limit_string)(f)
        return f
    return decorator


# ── Error handlers ────────────────────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return render_template('error.html', code=404,
                           message='Page not found.'), 404

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 16 MB.'}), 413

@app.errorhandler(429)
def rate_limited(e):
    return jsonify({'error': 'Too many requests. Please wait before trying again.'}), 429

@app.errorhandler(500)
def server_error(e):
    logger.error(f"500 error: {e}")
    return render_template('error.html', code=500,
                           message='Internal server error. Please try again.'), 500


# ── Health check ──────────────────────────────────────────────────────────────
@app.route('/health')
def health():
    cnn_status = {
        module: is_cnn_available(module)
        for module in ('skin', 'oral', 'eye')
    }
    return jsonify({
        'status':     'ok',
        'service':    'ClarityMed AI',
        'timestamp':  time.time(),
        'cnn_models': cnn_status,
        'version':    '2.0.0',
    }), 200


# ── Public routes ─────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('about.html')

@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'GET' and 'user_id' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'Invalid request'}), 400

        username = data.get('username', '').strip()
        password = data.get('password', '')

        if not username or not password:
            return jsonify({'success': False, 'error': 'Please fill all fields'})
        if len(username) > 50 or len(password) > 200:
            return jsonify({'success': False, 'error': 'Invalid input length'})

        user = get_user_by_username(username)
        if not user:
            # Timing-safe: always hash even on fail to prevent user enumeration
            bcrypt.generate_password_hash('dummy_check')
            return jsonify({'success': False, 'error': 'Invalid username or password'})
        if not bcrypt.check_password_hash(user['password_hash'], password):
            return jsonify({'success': False, 'error': 'Invalid username or password'})

        session.permanent = True
        session['user_id']  = user['id']
        session['username'] = user['username']
        logger.info(f"Login: user '{username}' (id={user['id']})")
        return jsonify({'success': True, 'redirect': '/dashboard'})

    return render_template('login.html')


@app.route('/register', methods=['POST'])
def register():
    data = request.get_json()
    if not data:
        return jsonify({'success': False, 'error': 'Invalid request'}), 400

    username = data.get('username', '').strip()
    email    = data.get('email', '').strip().lower()
    password = data.get('password', '')

    if not username or not email or not password:
        return jsonify({'success': False, 'error': 'Please fill all fields'})
    if len(username) > 50 or len(email) > 100 or len(password) > 200:
        return jsonify({'success': False, 'error': 'Invalid input length'})
    if not EMAIL_RE.match(email):
        return jsonify({'success': False, 'error': 'Invalid email address'})
    if len(password) < 8:
        return jsonify({'success': False,
                        'error': 'Password must be at least 8 characters'})
    # Reject usernames with special chars
    if not re.match(r'^[a-zA-Z0-9_.-]+$', username):
        return jsonify({'success': False,
                        'error': 'Username may only contain letters, numbers, _ . -'})

    if get_user_by_username(username):
        return jsonify({'success': False, 'error': 'Username already taken'})

    password_hash = bcrypt.generate_password_hash(password).decode('utf-8')
    ok = create_user(username, email, password_hash)
    if not ok:
        return jsonify({'success': False, 'error': 'Registration failed. Please try again.'})

    logger.info(f"Register: new user '{username}'")
    return jsonify({'success': True, 'message': 'Account created! Please login.'})


@app.route('/logout')
def logout():
    username = session.get('username', 'Unknown')
    session.clear()
    logger.info(f"Logout: user '{username}'")
    return redirect(url_for('login'))


# ── Authenticated routes ───────────────────────────────────────────────────────
@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html',
                           username=session.get('username', 'User'))


@app.route('/scan')
@login_required
def scan():
    module = request.args.get('module', 'skin')
    if module not in ('skin', 'oral', 'eye'):
        abort(400)
    return render_template('scan.html', module=module)


@app.route('/predict', methods=['POST'])
@login_required
def predict():
    """
    Main prediction endpoint.
    Pipeline:
      1. Validate file presence + extension
      2. Read bytes + size check
      3. Medical image quality gate (rejects blank/dark/uniform images)
      4. Run module-specific predictor (CNN if available, else feature-based)
      5. Enrich result with patient info, hospitals, report ID
      6. Persist to DB
    """
    file   = request.files.get('image')
    module = request.form.get('module', 'skin')

    # ── Validate inputs ──
    if not file or file.filename == '':
        return jsonify({'error': 'No image provided'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Use PNG, JPG, JPEG, or WebP.'}), 400
    if module not in ('skin', 'oral', 'eye'):
        return jsonify({'error': 'Invalid module'}), 400

    img_bytes = file.read()

    if len(img_bytes) > 16 * 1024 * 1024:
        return jsonify({'error': 'File exceeds 16 MB limit'}), 413

    # ── Medical image quality gate ──
    valid, reason = validate_image_quality(img_bytes)
    if not valid:
        return jsonify({
            'error': f'Image quality issue: {reason}',
            'quality_error': True,
        }), 422

    try:
        # ── Run prediction ──
        if module == 'skin':
            result = predict_skin(img_bytes)
        elif module == 'oral':
            result = predict_oral(img_bytes)
        else:
            result = predict_eye(img_bytes)

        # ── Enrich result ──
        result['report_id']        = generate_report_id()
        result['patient_name']     = request.form.get('patient_name',     'N/A')
        result['patient_age']      = request.form.get('patient_age',      'N/A')
        result['patient_gender']   = request.form.get('patient_gender',   'N/A')
        result['patient_location'] = request.form.get('patient_location', 'N/A')
        result['duration']         = request.form.get('duration',         'N/A')
        result['description']      = request.form.get('description',      '')
        result['medications']      = request.form.get('medications',      '')
        result['infection_location'] = request.form.get('infection_location', '')

        # ── Hospital recommendations ──
        hospitals = recommend_hospitals(module, result.get('risk', 'LOW'))
        result['hospitals'] = hospitals

        # ── Save to DB ──
        save_scan({
            'user_id':          session['user_id'],
            'report_id':        result['report_id'],
            'module':           module,
            'module_name':      result.get('module_name', module),
            'condition':        result.get('condition'),
            'confidence':       result.get('confidence'),
            'risk':             result.get('risk'),
            'recommendation':   result.get('recommendation'),
            'cost_min':         result.get('cost_min'),
            'cost_max':         result.get('cost_max'),
            'patient_name':     result['patient_name'],
            'patient_age':      result['patient_age'],
            'patient_gender':   result['patient_gender'],
            'patient_location': result['patient_location'],
            'duration':         result['duration'],
            'description':      result['description'],
            'medications':      result['medications'],
            'infection_location': result['infection_location'],
        })

        del img_bytes
        logger.info(
            f"Predict OK: user={session['user_id']} module={module} "
            f"condition='{result.get('condition')}' risk={result.get('risk')} "
            f"conf={result.get('confidence')}% band='{result.get('confidence_band','?')}' "
            f"cnn={result.get('cnn_used', False)}"
        )
        return jsonify(result)

    except Exception as e:
        logger.exception(f"Prediction failed: {e}")
        return jsonify({'error': 'Prediction failed. Please try again.'}), 500


@app.route('/history')
@login_required
def history():
    scans = get_user_scans(session['user_id'])
    for s in scans:
        if s.get('created_at'):
            s['created_at'] = str(s['created_at'])
    return render_template('history.html',
                           username=session.get('username', 'User'),
                           scans=scans)


@app.route('/report')
@login_required
def report():
    return render_template('report.html',
                           username=session.get('username', 'User'))


@app.route('/gradcam', methods=['POST'])
@login_required
def gradcam():
    """Generate and return a Grad-CAM heatmap for the uploaded image."""
    file   = request.files.get('image')
    module = request.form.get('module', 'skin')

    if not file or file.filename == '':
        return jsonify({'error': 'No image provided'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400
    if module not in ('skin', 'oral', 'eye'):
        return jsonify({'error': 'Invalid module'}), 400

    img_bytes = file.read()
    try:
        heatmap_b64 = generate_gradcam_for_module(module, img_bytes)
        if heatmap_b64:
            return jsonify({'heatmap': heatmap_b64})
        else:
            return jsonify({'error': 'Model not loaded or Grad-CAM unavailable'}), 503
    except Exception as e:
        logger.exception(f'Grad-CAM failed: {e}')
        return jsonify({'error': 'Grad-CAM generation failed'}), 500


@app.route('/report/download/<report_id>')
@login_required
def download_report(report_id):
    """Download a scan report as a PDF file."""
    # Validate report_id format
    if not re.match(r'^CMR-[A-F0-9]{8}$', report_id):
        abort(400)

    scan = get_scan_by_report_id(report_id)
    if not scan:
        abort(404)
    if scan.get('user_id') != session['user_id']:
        abort(403)

    try:
        pdf_bytes = generate_pdf(scan)
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'ClarityMed_{report_id}.pdf'
        )
    except Exception as e:
        logger.exception(f"PDF generation failed for {report_id}: {e}")
        return jsonify({'error': 'Could not generate PDF'}), 500


@app.route('/api/scans')
@login_required
def api_scans():
    scans = get_user_scans(session['user_id'])
    for s in scans:
        if s.get('created_at'):
            s['created_at'] = str(s['created_at'])
    return jsonify(scans)


@app.route('/api/cnn-status')
@login_required
def api_cnn_status():
    """Return CNN model availability for each module."""
    return jsonify({
        module: is_cnn_available(module)
        for module in ('skin', 'oral', 'eye')
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)