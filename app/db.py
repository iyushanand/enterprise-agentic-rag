import sqlite3
import json
import os
from pathlib import Path
from datetime import datetime, timedelta
from app.config import settings

def init_db():
    db_path = settings.db_absolute_path
    # Ensure data directory exists
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # 1. Create tickets table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tickets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        status TEXT NOT NULL,
        owner TEXT NOT NULL,
        priority TEXT NOT NULL,
        created_date TEXT NOT NULL,
        description TEXT
    )
    """)
    
    # 2. Create document chunks table (for BM25 search fallback)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS doc_chunks (
        chunk_id TEXT PRIMARY KEY,
        document_name TEXT NOT NULL,
        chunk_index INTEGER NOT NULL,
        text TEXT NOT NULL,
        metadata_json TEXT NOT NULL
    )
    """)
    
    conn.commit()
    
    # Check if tickets table is empty and seed it if needed
    cursor.execute("SELECT COUNT(*) FROM tickets")
    count = cursor.fetchone()[0]
    
    if count == 0:
        seed_tickets(conn)
        
    conn.close()

def seed_tickets(conn):
    cursor = conn.cursor()
    
    # Generate dates relative to current date
    base_date = datetime.now()
    
    tickets_data = [
        ("SSO Login Failure - Active Directory", "Open", "John Doe", "High", 5, 
         "Users in the EU-West region are experiencing authentication errors (code: 50021) when trying to log in via Microsoft Azure AD. Local networks seem unaffected."),
        
        ("VPN Disconnects every 15 minutes", "In Progress", "Sarah Connor", "Medium", 3, 
         "Mac OS clients using the Cisco AnyConnect client report drops every 15 minutes. Re-authentication succeeds immediately but interrupts video calls."),
        
        ("API Gateway Rate Limit Exceeded", "Resolved", "David Webb", "Low", 1, 
         "The API Gateway throttled requests for client ID 'AcmeCorp' on 2026-06-12. Limit was reset and client was advised to optimize call rates."),
        
        ("Billing discrepancy on Q2 invoice", "Open", "Emily Blunt", "Medium", 4, 
         "Client reports being billed for 150 seats instead of 120 seats as per their contract amendment. Needs sales verification."),
        
        ("PostgreSQL Database CPU Spikes", "In Progress", "Michael Scott", "High", 2, 
         "Production database pg-db-01 is experiencing CPU utilization above 95%. Queries to the transactions table seem to be slow-loading."),
        
        ("CRM Data Sync Interrupted", "Open", "John Doe", "Medium", 6, 
         "HubSpot data is not sync'ing to internal database tables. Last successful sync occurred 24 hours ago. Error indicates Token Expired."),
        
        ("New Hire Laptop Provisioning", "Resolved", "Sarah Connor", "Low", 8, 
         "Standard developer laptop provisioning completed for new engineer joining on 2026-06-18. Laptop shipped via FedEx."),
        
        ("Critical security vulnerability in log4j", "Open", "David Webb", "Critical", 1, 
         "Security scan identified outdated log4j packages on internal logging service logs-collector-03. Needs immediate patch version update."),
        
        ("Slow load times on Checkout page", "In Progress", "Emily Blunt", "High", 4, 
         "Telemetry shows page load times averaging 8.2 seconds for the checkout page. Seems related to third-party shipping API latency."),
        
        ("Reset password email not sending", "Resolved", "John Doe", "Medium", 10, 
         "SendGrid API credentials expired. Replaced key in secret manager, reset emails are now delivering normally."),
        
        ("Request for access to AWS S3 'reports'", "Open", "Sarah Connor", "Low", 3, 
         "Analyst team requests read access to the s3://enterprise-financial-reports bucket for quarterly planning."),
        
        ("Kubernetes Pod CrashLoopBackOff", "In Progress", "David Webb", "High", 2, 
         "The billing-service deployment is crashing on startup. Logs show: 'Connection refused to redis-service:6379'."),
        
        ("Duplicate transactions in sandbox", "Open", "Michael Scott", "Medium", 7, 
         "Test API clients reporting that charging calls are returning duplicate transaction records under highly concurrent testing scenarios."),
        
        ("Jira Cloud integration failure", "Resolved", "Emily Blunt", "Low", 12, 
         "OAuth callback endpoint was misconfigured after server migration. Corrected base URL and re-authorized integration."),
        
        ("Memory leak in web scraper worker", "In Progress", "John Doe", "Medium", 5, 
         "Scraper worker node crash every 4 hours due to Out-Of-Memory. Suspect unreleased HTTP clients inside the beautifulsoup parsing loop."),
        
        ("Inquiry regarding Enterprise SLA", "Open", "Sarah Connor", "Low", 9, 
         "Customer 'GlobalCorp' wants a formal report of our uptime stats for Q1 to verify against SLA guarantees in their contract."),
        
        ("Expired SSL certificate on staging", "Resolved", "David Webb", "High", 2, 
         "Staging certificate expired. Let's Encrypt bot failed renewal due to DNS validation timeout. Manual renewal triggered successfully."),
        
        ("GitHub actions runner offline", "In Progress", "Michael Scott", "Medium", 3, 
         "Self-hosted runner on EC2 instance i-0abcdef123 is offline. Health checks show instance is running, but runner service is inactive."),
        
        ("Mobile app crash on Android 14", "Open", "Emily Blunt", "High", 6, 
         "Multiple user crash reports in Play Console showing NullPointerException in NotificationCompat manager on Android 14."),
        
        ("Export to CSV failing for large tables", "Resolved", "John Doe", "Low", 11, 
         "Exporting tables with >50k rows causes browser timeout. Implemented server-side streaming download and zipped CSV file delivery.")
    ]
    
    for title, status, owner, priority, days_ago, description in tickets_data:
        created_date = (base_date - timedelta(days=days_ago)).strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute("""
        INSERT INTO tickets (title, status, owner, priority, created_date, description)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (title, status, owner, priority, created_date, description))
        
    conn.commit()

def get_db_connection():
    db_path = settings.db_absolute_path
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

def insert_chunk(chunk_id, doc_name, index, text, metadata):
    conn = sqlite3.connect(settings.db_absolute_path)
    cursor = conn.cursor()
    cursor.execute("""
    INSERT OR REPLACE INTO doc_chunks (chunk_id, document_name, chunk_index, text, metadata_json)
    VALUES (?, ?, ?, ?, ?)
    """, (chunk_id, doc_name, index, text, json.dumps(metadata)))
    conn.commit()
    conn.close()

def get_all_chunks():
    conn = sqlite3.connect(settings.db_absolute_path)
    cursor = conn.cursor()
    cursor.execute("SELECT chunk_id, document_name, chunk_index, text, metadata_json FROM doc_chunks")
    rows = cursor.fetchall()
    conn.close()
    
    chunks = []
    for row in rows:
        chunks.append({
            "chunk_id": row[0],
            "document_name": row[1],
            "chunk_index": row[2],
            "text": row[3],
            "metadata": json.loads(row[4])
        })
    return chunks
