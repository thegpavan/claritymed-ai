import mysql.connector
from mysql.connector import pooling, Error
from config import Config
import logging

logger = logging.getLogger(__name__)

# ── Connection Pool (industry standard — avoids opening/closing per query) ──
_pool = None

def _get_pool():
    global _pool
    if _pool is None:
        _pool = pooling.MySQLConnectionPool(
            pool_name="claritymed_pool",
            pool_size=5,
            host=Config.DB_HOST,
            user=Config.DB_USER,
            password=Config.DB_PASSWORD,
            database=Config.DB_NAME,
            autocommit=False
        )
    return _pool

def get_db():
    return _get_pool().get_connection()

# ── Users ──

def get_user_by_username(username):
    conn = cursor = None
    try:
        conn = get_db()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE username = %s", (username,))
        return cursor.fetchone()
    except Error as e:
        logger.error(f"DB error get_user_by_username: {e}")
        return None
    finally:
        if cursor: cursor.close()
        if conn:   conn.close()

def get_user_by_id(user_id):
    conn = cursor = None
    try:
        conn = get_db()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,))
        return cursor.fetchone()
    except Error as e:
        logger.error(f"DB error get_user_by_id: {e}")
        return None
    finally:
        if cursor: cursor.close()
        if conn:   conn.close()

def create_user(username, email, password_hash):
    conn = cursor = None
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO users (username, email, password_hash) VALUES (%s, %s, %s)",
            (username, email, password_hash)
        )
        conn.commit()
        return True
    except Error as e:
        if conn: conn.rollback()
        logger.error(f"DB error create_user: {e}")
        return False
    finally:
        if cursor: cursor.close()
        if conn:   conn.close()

# ── Scans ──

def save_scan(data):
    conn = cursor = None
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO scans (
                user_id, report_id, module, module_name,
                condition_detected, confidence, risk_level,
                recommendation, cost_min, cost_max,
                patient_name, patient_age, patient_gender,
                patient_location, duration, description, medications, infection_location
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, (
            data.get('user_id'), data.get('report_id'), data.get('module'),
            data.get('module_name'), data.get('condition'), data.get('confidence'),
            data.get('risk'), data.get('recommendation'), data.get('cost_min'),
            data.get('cost_max'), data.get('patient_name'), data.get('patient_age'),
            data.get('patient_gender'), data.get('patient_location'),
            data.get('duration'), data.get('description'), data.get('medications'),
            data.get('infection_location')
        ))
        conn.commit()
        return True
    except Error as e:
        if conn: conn.rollback()
        logger.error(f"DB error save_scan: {e}")
        return False
    finally:
        if cursor: cursor.close()
        if conn:   conn.close()

def get_user_scans(user_id):
    conn = cursor = None
    try:
        conn = get_db()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT * FROM scans WHERE user_id = %s ORDER BY created_at DESC",
            (user_id,)
        )
        return cursor.fetchall()
    except Error as e:
        logger.error(f"DB error get_user_scans: {e}")
        return []
    finally:
        if cursor: cursor.close()
        if conn:   conn.close()

def get_scan_by_report_id(report_id):
    conn = cursor = None
    try:
        conn = get_db()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM scans WHERE report_id = %s", (report_id,))
        return cursor.fetchone()
    except Error as e:
        logger.error(f"DB error get_scan_by_report_id: {e}")
        return None
    finally:
        if cursor: cursor.close()
        if conn:   conn.close()

# ── Hospitals ──

def get_hospitals(module):
    conn = cursor = None
    try:
        conn = get_db()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM hospitals WHERE module = %s", (module,))
        return cursor.fetchall()
    except Error as e:
        logger.error(f"DB error get_hospitals: {e}")
        return []
    finally:
        if cursor: cursor.close()
        if conn:   conn.close()