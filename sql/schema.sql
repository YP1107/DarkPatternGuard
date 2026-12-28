CREATE DATABASE IF NOT EXISTS darkpatternguard
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;
USE darkpatternguard;

CREATE TABLE IF NOT EXISTS monitored_pages (
    id INT AUTO_INCREMENT PRIMARY KEY,
    shop_name VARCHAR(120) NOT NULL,
    page_url VARCHAR(500) NOT NULL UNIQUE,
    stage VARCHAR(20) NOT NULL DEFAULT 'checkout',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    CONSTRAINT chk_page_stage CHECK (stage IN ('listing', 'basket', 'checkout'))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS page_snapshots (
    id INT AUTO_INCREMENT PRIMARY KEY,
    page_id INT NOT NULL,
    content_text MEDIUMTEXT NOT NULL,
    content_hash CHAR(64) NOT NULL,
    captured_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    FOREIGN KEY (page_id) REFERENCES monitored_pages(id) ON DELETE CASCADE,
    INDEX idx_page_captured (page_id, captured_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS risk_flags (
    id INT AUTO_INCREMENT PRIMARY KEY,
    page_id INT NOT NULL,
    snapshot_id INT NOT NULL,
    previous_snapshot_id INT NULL,
    changed_snippet TEXT NOT NULL,
    snippet_hash CHAR(64) NOT NULL,
    label VARCHAR(30) NOT NULL,
    confidence DECIMAL(5,4) NULL,
    model_used VARCHAR(80) NOT NULL,
    explanation TEXT NULL,
    citation_source VARCHAR(255) NULL,
    reviewed_label VARCHAR(30) NULL,
    created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    FOREIGN KEY (page_id) REFERENCES monitored_pages(id) ON DELETE CASCADE,
    FOREIGN KEY (snapshot_id) REFERENCES page_snapshots(id) ON DELETE CASCADE,
    FOREIGN KEY (previous_snapshot_id) REFERENCES page_snapshots(id) ON DELETE SET NULL,
    UNIQUE KEY uq_flag (snapshot_id, model_used, label, snippet_hash),
    CONSTRAINT chk_flag_label CHECK (label IN
        ('drip_pricing', 'false_urgency', 'default_optin', 'misleading_review', 'none', 'unclear')),
    CONSTRAINT chk_reviewed_label CHECK (reviewed_label IS NULL OR reviewed_label IN
        ('drip_pricing', 'false_urgency', 'default_optin', 'misleading_review', 'none'))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;