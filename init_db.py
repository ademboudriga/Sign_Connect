import mysql.connector
from mysql.connector import Error
import os

def init_database():
    config = {
        'host': 'localhost',
        'user': 'root',
        'password': ''
    }
    
    db_name = "sign_language_db"
    
    try:
        conn = mysql.connector.connect(**config)
        cursor = conn.cursor(buffered=True)
        
        # Create database
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {db_name}")
        cursor.execute(f"USE {db_name}")
        
        # Create Tables
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS sign_languages (
            id INT AUTO_INCREMENT PRIMARY KEY,
            name VARCHAR(50) UNIQUE NOT NULL,
            country VARCHAR(100),
            description TEXT
        )""")
        
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS dictionary_entries (
            id INT AUTO_INCREMENT PRIMARY KEY,
            language_id INT NOT NULL,
            type ENUM('alphabet', 'word') NOT NULL,
            symbol VARCHAR(10),
            word VARCHAR(100),
            meaning VARCHAR(255),
            FOREIGN KEY (language_id) REFERENCES sign_languages(id) ON DELETE CASCADE
        )""")
        
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS media (
            id INT AUTO_INCREMENT PRIMARY KEY,
            entry_id INT NOT NULL,
            type ENUM('image', 'video') NOT NULL,
            url TEXT NOT NULL,
            description TEXT,
            FOREIGN KEY (entry_id) REFERENCES dictionary_entries(id) ON DELETE CASCADE
        )""")

        # Seed Languages
        cursor.execute("INSERT IGNORE INTO sign_languages (name, country) VALUES ('ASL', 'USA'), ('ARSL', 'Arab World')")
        
        # Get Language ID for ASL
        cursor.execute("SELECT id FROM sign_languages WHERE name = 'ASL'")
        asl_id = cursor.fetchone()[0]
        
        # Seed initial data from dataset folder
        dataset_path = 'dataset'
        if os.path.exists(dataset_path):
            files = os.listdir(dataset_path)
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                media_type = None
                if ext == '.mp4':
                    media_type = 'video'
                elif ext in ['.png', '.jpg', '.jpeg', '.webp']:
                    media_type = 'image'
                
                if media_type:
                    # Specific alias for hello_sign.png to match 'hello' query
                    word = file.replace(ext, '')
                    if word == 'hello_sign': word = 'hello'
                    
                    # Insert entry
                    cursor.execute("INSERT IGNORE INTO dictionary_entries (language_id, type, word) VALUES (%s, 'word', %s)", (asl_id, word))
                    
                    # Get ID (lastrowid doesn't work with INSERT IGNORE if it skips)
                    cursor.execute("SELECT id FROM dictionary_entries WHERE word = %s AND language_id = %s", (word, asl_id))
                    entry_id = cursor.fetchone()[0]
                    
                    # Insert media
                    cursor.execute("INSERT IGNORE INTO media (entry_id, type, url) VALUES (%s, %s, %s)", (entry_id, media_type, file))

        conn.commit()
        print("Database initialized successfully!")
        
    except Error as e:
        print(f"Error: {e}")
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()

if __name__ == "__main__":
    init_database()
