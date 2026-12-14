import os
import csv
import psycopg2
from psycopg2 import sql
from dotenv import load_dotenv
load_dotenv()

DB_CONFIG  = {
    'host': os.environ['host'],
    'port': os.environ['port'],
    'database': os.environ['database'],
    'user': os.environ['user'],
    'password': os.environ['password']
}

CSV_DIR = "data"

conn = psycopg2.connect(**DB_CONFIG)
