-- ============================================================
-- ClarityMed AI — Database Performance Indexes (v2)
-- Compatible with MySQL 8.0
-- Run: mysql -u root -p claritymed_db < database/migrations/add_indexes.sql
-- ============================================================

-- Suppress duplicate key errors (safe re-run)
SET @OLD_SQL_NOTES=@@SQL_NOTES, SQL_NOTES=0;

-- ── Users table ──────────────────────────────────────────────────────────────
SET @sql = IF((SELECT COUNT(*) FROM information_schema.statistics
    WHERE table_schema=DATABASE() AND table_name='users' AND index_name='idx_users_username') = 0,
    'ALTER TABLE users ADD INDEX idx_users_username (username)', 'SELECT 1');
PREPARE stmt FROM @sql; EXECUTE stmt; DEALLOCATE PREPARE stmt;

SET @sql = IF((SELECT COUNT(*) FROM information_schema.statistics
    WHERE table_schema=DATABASE() AND table_name='users' AND index_name='idx_users_email') = 0,
    'ALTER TABLE users ADD INDEX idx_users_email (email)', 'SELECT 1');
PREPARE stmt FROM @sql; EXECUTE stmt; DEALLOCATE PREPARE stmt;

-- ── Scans table ───────────────────────────────────────────────────────────────
SET @sql = IF((SELECT COUNT(*) FROM information_schema.statistics
    WHERE table_schema=DATABASE() AND table_name='scans' AND index_name='idx_scans_user_id') = 0,
    'ALTER TABLE scans ADD INDEX idx_scans_user_id (user_id)', 'SELECT 1');
PREPARE stmt FROM @sql; EXECUTE stmt; DEALLOCATE PREPARE stmt;

SET @sql = IF((SELECT COUNT(*) FROM information_schema.statistics
    WHERE table_schema=DATABASE() AND table_name='scans' AND index_name='idx_scans_report_id') = 0,
    'ALTER TABLE scans ADD INDEX idx_scans_report_id (report_id)', 'SELECT 1');
PREPARE stmt FROM @sql; EXECUTE stmt; DEALLOCATE PREPARE stmt;

SET @sql = IF((SELECT COUNT(*) FROM information_schema.statistics
    WHERE table_schema=DATABASE() AND table_name='scans' AND index_name='idx_scans_created_at') = 0,
    'ALTER TABLE scans ADD INDEX idx_scans_created_at (created_at)', 'SELECT 1');
PREPARE stmt FROM @sql; EXECUTE stmt; DEALLOCATE PREPARE stmt;

SET @sql = IF((SELECT COUNT(*) FROM information_schema.statistics
    WHERE table_schema=DATABASE() AND table_name='scans' AND index_name='idx_scans_module') = 0,
    'ALTER TABLE scans ADD INDEX idx_scans_module (module)', 'SELECT 1');
PREPARE stmt FROM @sql; EXECUTE stmt; DEALLOCATE PREPARE stmt;

-- ── Audit log table ───────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS audit_logs (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    user_id     INT          NULL,
    event       VARCHAR(100) NOT NULL,
    ip_address  VARCHAR(45)  NULL,
    details     JSON         NULL,
    created_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_audit_user    (user_id),
    INDEX idx_audit_event   (event),
    INDEX idx_audit_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

SET SQL_NOTES=@OLD_SQL_NOTES;

SELECT 'ClarityMed DB migration applied successfully (MySQL 8.0 compatible).' AS status;
