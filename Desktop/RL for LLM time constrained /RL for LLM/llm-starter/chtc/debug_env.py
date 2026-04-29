import os
import sys
import subprocess

def check_package(name):
    try:
        __import__(name)
        print(f"[OK] {name} is importable")
    except ImportError:
        print(f"[ERROR] {name} NOT FOUND")

print("--- Environment Debug ---")
print(f"Python version: {sys.version}")
print(f"Current Working Directory: {os.getcwd()}")
print(f"PYTHONPATH: {os.environ.get('PYTHONPATH', 'Not set')}")
print(f"HOME: {os.environ.get('HOME', 'Not set')}")

print("\n--- Package Checks ---")
check_package("gymnasium")
check_package("minigrid")
check_package("pandas")
check_package("verl")

print("\n--- Directory Checks ---")
home = os.environ.get('HOME', '')
data_dir = os.path.join(home, 'data/babyai')
print(f"Checking for data dir: {data_dir}")
if os.path.exists(data_dir):
    print(f"Contents of {data_dir}: {os.listdir(data_dir)}")
else:
    print(f"Directory {data_dir} does NOT exist.")

print("\n--- Verlog Check ---")
verlog_path = "Verlog/examples/data_preprocess/babyai.py"
if os.path.exists(verlog_path):
    print(f"Verlog script found at {verlog_path}")
else:
    print(f"Verlog script NOT FOUND at {verlog_path}")
    print(f"Root contents: {os.listdir('.')}")
