CREATE DATABASE IF NOT EXISTS claritymed_db;
USE claritymed_db;

CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) UNIQUE NOT NULL,
    email VARCHAR(100) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Updated scans table with all required columns
CREATE TABLE IF NOT EXISTS scans (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT,
    report_id VARCHAR(20),
    module VARCHAR(20) NOT NULL,
    module_name VARCHAR(50),
    condition_detected VARCHAR(100),
    confidence FLOAT,
    risk_level VARCHAR(10),
    recommendation TEXT,
    cost_min INT,
    cost_max INT,
    patient_name VARCHAR(100),
    patient_age VARCHAR(10),
    patient_gender VARCHAR(20),
    patient_location VARCHAR(100),
    duration VARCHAR(50),
    description TEXT,
    medications TEXT,
    infection_location VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS hospitals (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(150) NOT NULL,
    city VARCHAR(50),
    state VARCHAR(50),
    department VARCHAR(100),
    phone VARCHAR(20),
    module VARCHAR(20)
);

-- Insert hospitals only if not already present
INSERT IGNORE INTO hospitals (name, city, state, department, phone, module) VALUES
('Hassan Institute of Medical Sciences', 'Hassan', 'Karnataka', 'Dermatology', NULL, 'skin'),
('Columbia Asia Hospital', 'Bengaluru', 'Karnataka', 'Skin and Cosmetology', NULL, 'skin'),
('Manipal Hospital', 'Mangalore', 'Karnataka', 'Dermatology', NULL, 'skin'),
('Hassan Institute of Medical Sciences', 'Hassan', 'Karnataka', 'Dental and Oral', NULL, 'oral'),
('Kidwai Memorial Hospital', 'Bengaluru', 'Karnataka', 'Oral Oncology', NULL, 'oral'),
('KMC Hospital', 'Mangalore', 'Karnataka', 'Dentistry', NULL, 'oral'),
('Hassan Institute of Medical Sciences', 'Hassan', 'Karnataka', 'Ophthalmology', NULL, 'eye'),
('Narayana Nethralaya', 'Bengaluru', 'Karnataka', 'Eye Care', NULL, 'eye'),
('Manipal Hospital', 'Mangalore', 'Karnataka', 'Ophthalmology', NULL, 'eye');
