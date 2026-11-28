# This script synchronizes local attendance records and associated images to a live server.

import os
import base64    #Encodes image data for transmission, if needed.
import argparse  #Allows you to pass command-line options to the script.
import csv       #Reads attendance data from a CSV file.
import io        #Handles in-memory text streams, such as when building the CSV content.
from pathlib import Path
from datetime import datetime, timedelta

import requests
from core.database import attendance_col

LIVE_BASE = os.getenv("LIVE_SYNC_URL", "https://mega4dx.megascale.co.in/backend/api/attendance")    #environment variable exists, the script uses that URL.
SYNC_SECRET = os.getenv("LIVE_SYNC_SECRET", "LOCAL_TEST_KEY")                      #configure a proper secret through the environment and ensure the server validates it.
ATTENDANCE_IMG_ROOT = Path(__file__).resolve().parents[1] / "attendance"           #The folder where attendance images are stored.
CSV_LOG_FILE = Path(__file__).resolve().parents[1] / "data" / "mobile_attendance.csv" #Path to the CSV file used for logging and fallback.

#lets you control how the script runs without modifying the source code.
def parse_args():
    parser = argparse.ArgumentParser(description="Sync local attendance and images to live Hostinger API.")
    parser.add_argument("--date", help="Date to sync, in YYYY-MM-DD format. Defaults to yesterday.")
    parser.add_argument("--upload-images", action="store_true", help="Upload attendance images for the date.")
    parser.add_argument("--skip-attendance", action="store_true", help="Do not sync attendance records; only upload images.")
    parser.add_argument("--all-dates", action="store_true", help="Sync all unique dates found in the CSV file.")
    parser.add_argument("--legacy", action="store_true", help="Use legacy endpoint-by-endpoint upload instead of batch.")
    return parser.parse_args()

# determines the target attendance date.
def get_sync_date(date_arg) -> str:     #You provide a date 
    if date_arg:
        return datetime.strptime(date_arg, "%Y-%m-%d").strftime("%Y-%m-%d")
    return (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")

#reads the CSV file and collects all unique dates from its first column.
def get_all_dates_from_csv() -> list[str]:
    if not CSV_LOG_FILE.exists():
        return []
    dates = set()
    with open(CSV_LOG_FILE, newline="", encoding="utf-8") as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if len(row) < 1:
                continue
            date_val = row[0].strip()
            try:
                datetime.strptime(date_val, "%Y-%m-%d")
                dates.add(date_val)
            except ValueError:
                continue
    return sorted(list(dates))
#Here's how it works:
# Checks whether the CSV file exists. If not, returns an empty list.
# Reads the CSV one row at a time.
# Extracts the first column as the date.
# Validates that the value matches the date format.
# Stores valid dates in a set, which removes duplicates.
# Sorts the dates and returns them as a list.

# reading attendance from PostgreSQL
def load_local_attendance_legacy(date_str: str):
    print(f"Reading local PostgreSQL attendance for {date_str}...")
    try:
        doc = attendance_col.find_one({"date": date_str})
        
        #Check whether attendance records exist
        if doc and doc.get("attendance"):
            records = []
            for raw_name, record in doc["attendance"].items():
                name = raw_name.strip()
                if not name:
                    continue    # field is empty, the function falls through to the CSV fallback at the end
                rec = {       #Creates a new dictionary to hold cleaned attendance data.
                    "name": name,
                    "IN": record.get("IN"),
                    "OUT": record.get("OUT"),
                    "LUNCH_IN": record.get("LUNCH_IN"),
                    "LUNCH_OUT": record.get("LUNCH_OUT"),
                    "total_work": record.get("total_work") or record.get("totalTime"),
                    "status_type": record.get("status_type") or record.get("statusType") or "Absent",
                }
                records.append(rec)
            return records   #REPORT ALL RECORDS
    except Exception as e:
        print(f"Database query error: {e}. Falling back to CSV.")
    
    return load_attendance_rows_from_csv(date_str)

#reads an attendance CSV file and returns only the attendance records that match a specific date.
def load_attendance_rows_from_csv(date_str: str):
    if not CSV_LOG_FILE.exists():   # Check whether the CSV file exists
        raise FileNotFoundError(f"CSV log file not found at {CSV_LOG_FILE}")

    records = []
    with open(CSV_LOG_FILE, newline="", encoding="utf-8") as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if len(row) < 4:    #If a row has fewer than four columns, continue skips that row and moves to the next one.
                continue
            row_date, time_str, name, mode = row[0].strip(), row[1].strip(), row[2].strip(), row[3].strip()
            if row_date != date_str:   #if the row's date does not match the specified date string, it is skipped
                continue
            records.append({      #appends the record to the list 
                "name": name,
                "mode": mode,
                "time": time_str,
                "total_work": None,
                "status_type": "Present"
            })
    return records

# takes raw attendance records from a CSV file, groups them by employee, combines their clock-in/clock-out and lunch/break punches into one row per employee, and generates a new CSV string.
def consolidate_attendance_to_csv_string(date_str: str):
    if not CSV_LOG_FILE.exists():  # Check whether the CSV file exists
        raise FileNotFoundError(f"CSV log file not found at {CSV_LOG_FILE}")

    # Group punches by employee name
    punches_by_user = {}
    with open(CSV_LOG_FILE, newline="", encoding="utf-8") as csvfile:
        reader = csv.reader(csvfile)
        #Process each row and filter by date
        for row in reader:   
            if len(row) < 4:
                continue
            row_date = row[0].strip()
            if row_date != date_str:
                continue
            
            time_str = row[1].strip()
            name = row[2].strip()
            mode = row[3].strip()
            
            if name not in punches_by_user:   # If an employee is not yet in the dictionary, add them with an empty list
                punches_by_user[name] = []
            punches_by_user[name].append((time_str, mode))

    consolidated_rows = []           #This creates an empty list that will store the final attendance summary for each employee
    for name, user_punches in punches_by_user.items():  # Loop through each employee and their punches.
        user_punches.sort(key=lambda x: x[0])  # Sorts the punches by time.
        
        # Set up variables for each type of punch
        clock_in = ""   
        clock_in_photo = ""
        lunch_in = ""
        lunch_in_photo = ""
        lunch_out = ""
        lunch_out_photo = ""
        clock_out = ""
        clock_out_photo = ""
        
        ins = [p for p in user_punches if p[1] == "IN"]     # Filter all IN punches
        if ins:                                             #Select the first IN punch
            clock_in = ins[0][0]
            clock_in_photo = f"{clock_in.replace(':', '-')}_{name}_IN.jpg"            # Generate the clock-in photo filename
            
        lunch_ins = [p for p in user_punches if p[1] in ("LUNCH_IN", "BREAK_IN")]
        if lunch_ins:
            lunch_in = lunch_ins[0][0]
            lunch_in_photo = f"{lunch_in.replace(':', '-')}_{name}_{lunch_ins[0][1]}.jpg"
            
        lunch_outs = [p for p in user_punches if p[1] in ("LUNCH_OUT", "BREAK_OUT")]
        if lunch_outs:
            lunch_out = lunch_outs[0][0]
            lunch_out_photo = f"{lunch_out.replace(':', '-')}_{name}_{lunch_outs[0][1]}.jpg"
            
        outs = [p for p in user_punches if p[1] == "OUT"]
        if outs:
            clock_out = outs[-1][0]
            clock_out_photo = f"{clock_out.replace(':', '-')}_{name}_OUT.jpg"
            
        consolidated_rows.append({
            "name": name,
            "clock_in": clock_in,
            "clock_in_photo": clock_in_photo,
            "lunch_in": lunch_in,
            "lunch_in_photo": lunch_in_photo,
            "lunch_out": lunch_out,
            "lunch_out_photo": lunch_out_photo,
            "clock_out": clock_out,
            "clock_out_photo": clock_out_photo
        })
        
    output = io.StringIO()     #Create an in-memory output file(It behaves like a text file, but it doesn't create a physical file on your computer.)
    writer = csv.writer(output)   #The csv.writer object is then used to write data to this in-memory file.
    # Writes the header row to the CSV.
    writer.writerow([
        "name", "clock in", "clock in photo", 
        "lunch in", "lunch in photo", 
        "lunch out", "lunch out photo", 
        "clock out", "clock out photo"
    ])

    # Loop through the attendance records
    for row in consolidated_rows:
        writer.writerow([    #Write each employee's data into the CSV
            row["name"], 
            row["clock_in"], row["clock_in_photo"], 
            row["lunch_in"], row["lunch_in_photo"], 
            row["lunch_out"], row["lunch_out_photo"], 
            row["clock_out"], row["clock_out_photo"]
        ])
        
    return output.getvalue(), consolidated_rows
#output.getvalue() — retrieves all the CSV text written into the in-memory object as a string.
#consolidated_rows — returns the original consolidated attendance records, unchanged by this code.


# it takes photos stored on your computer and prepares them in a format that can be sent to an API or another system as text.(Base64-encoded string.)
def load_images_for_date(date_str: str) -> list[dict]:   
    images_dir = ATTENDANCE_IMG_ROOT / date_str    #Build the image folder path
    if not images_dir.exists():                 #Checks if the image folder exists
        print(f"No image folder found at {images_dir}")
        return []

    # an empty list that will store the image information
    images_payload = []
    for image_path in sorted(images_dir.iterdir()):     #Loop through the files in the folder
        if not image_path.is_file():                   #Check if the file is a file
            continue
        if image_path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):   #Check if the file is an image
            continue
        with open(image_path, "rb") as f:              #Open the image file in binary read mode
            image_bytes = f.read()                       #Read the image file in binary mode
        images_payload.append({
            "filename": image_path.name,               #Get the filename
            "imageBase64": base64.b64encode(image_bytes).decode("ascii")   #Encode the image in base64
        })
    return images_payload

#synchronizes attendance data and images for a specific date to a live server using a single HTTP POST request.
def sync_date_batch(date_str: str, upload_images_flag: bool, skip_attendance_flag: bool) -> bool:
    print(f"\n--- Starting Batch Sync for {date_str} ---")
    
    csv_base64 = None     #It allows the function to check later whether attendance data is available for upload
    if not skip_attendance_flag:       # Generate attendance CSV data
        try:
            csv_string, rows = consolidate_attendance_to_csv_string(date_str)
            if rows:     #Check if attendance data is available
                csv_base64 = base64.b64encode(csv_string.encode('utf-8')).decode('ascii')    #Encode the CSV data in base64
                print(f"Consolidated CSV generated with {len(rows)} employees.")
            else:
                print(f"No attendance data found in CSV for {date_str}.")
        except Exception as e:
            print(f"Error consolidating CSV for {date_str}: {e}")

    #Load images for the date
    images_payload = []
    if upload_images_flag:
        images_payload = load_images_for_date(date_str)
        print(f"Loaded {len(images_payload)} images for upload.")

    # Check whether anything needs to be synchronized
    if not csv_base64 and not images_payload:
        print(f"Nothing to sync for date {date_str}.")
        return False

    #Construct the API URL
    url = f"{LIVE_BASE}/upload-batch"
    # prepare the payload with CSV and images (if any) Python dictionary that will be sent to the server as JSON
    payload = {
        "secret": SYNC_SECRET,
        "date": date_str,
        "csvBase64": csv_base64,
        "images": images_payload if images_payload else None
    }
    
    print(f"Sending request to {url}...")
    response = requests.post(url, json=payload, timeout=300)   #The relatively long timeout may be useful when uploading many images or large amounts of attendance data.
    try:
        response.raise_for_status()   # success behavior is based on the HTTP status code
    except requests.exceptions.HTTPError:     #If the response status is not in the 200–299 range (often indicating an error), this line raises an HTTPError exception.
        print("Batch sync failed with status:", response.status_code)
        try:
            print("Server response:", response.text)
        except Exception:
            pass
        raise
    
    print(f"Batch sync successful for {date_str}:", response.json())
    return True

# that send attendance records and attendance images to a live server using HTTP POST requests
def send_attendance_batch_legacy(date_str: str, attendance_data: list[dict]):     #uploads attendance data for a particular date
    url = f"{LIVE_BASE}/import-day"    #creates the URL of the server endpoint
    #prepares a Python dictionary called payload that contains
    payload = {
        "secret": SYNC_SECRET,    #is used to verify the authenticity of the request
        "date": date_str,
        "attendanceData": attendance_data
    }
    print(f"Sending {len(attendance_data)} attendance records to {url} (Legacy)...")
    response = requests.post(url, json=payload, timeout=60)   #
    response.raise_for_status()
    return response.json()

#uploads images one at a time, rather than sending all images in a single request.
def upload_images_legacy(date_str: str):  #creates a path to the folder containing images for the specified dat
    images_dir = ATTENDANCE_IMG_ROOT / date_str   #/ operator here joins filesystem path components
    if not images_dir.exists():
        print(f"No image folder found at {images_dir}")
        return []

    results = []     # empty list to collect the response from each image upload
    for image_path in sorted(images_dir.iterdir()):    # lists the immediate contents of the directory
        if not image_path.is_file():    # checks if the current path points to a file (as opposed to a directory)
            continue
        print(f"Uploading image (Legacy): {image_path.name}")
        with open(image_path, "rb") as f:  #Opens the image file in binary read mode
            image_bytes = f.read()     #reads the content of the image file into memory as bytes

        payload = {
            "secret": SYNC_SECRET,
            "date": date_str,
            "filename": image_path.name,
            "imageBase64": base64.b64encode(image_bytes).decode("ascii")
            #base64.b64encode(image_bytes) converts the bytes to Base64 bytes.
            #.decode("ascii") converts those Base64 bytes into a normal Python string
        }
        url = f"{LIVE_BASE}/upload-image"   #the URL for the legacy image upload endpoint on the live server
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        results.append({"image": image_path.name, "response": response.json()})

    return results

#supports two sync modes: legacy mode and normal mode, with optional attendance syncing and image uploading.
def main():
    args = parse_args()         #   stores those arguments

    #checks whether the user wants to synchronize all dates or just one.
    if args.all_dates:
        dates_to_sync = get_all_dates_from_csv()
        print(f"Found {len(dates_to_sync)} unique dates in CSV to sync: {dates_to_sync}")
    else:
        dates_to_sync = [get_sync_date(args.date)]
        print(f"Syncing date: {dates_to_sync[0]}")

        #checks whether the user wants to synchronize all dates or just one.
    for date_str in dates_to_sync:   
        if args.legacy:             #Check whether legacy mode is enabled
            if not args.skip_attendance:
                attendance_data = load_local_attendance_legacy(date_str)    #data for the current date from a local source,
                if attendance_data:
                    res = send_attendance_batch_legacy(date_str, attendance_data)     #sends the attendance data to the live server using the legacy endpoint
                    print("Legacy attendance sync result:", res)
            if args.upload_images:      #Uploads the images for the current date
                res = upload_images_legacy(date_str)
                print(f"Legacy uploaded {len(res)} images.")
        else:                    #Normal mode enabled
            sync_date_batch(date_str, upload_images_flag=args.upload_images, skip_attendance_flag=args.skip_attendance)


if __name__ == "__main__":          #checks if the script is being run as the main program
    main()
