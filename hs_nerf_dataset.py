import os
import zipfile
import requests

# 1. Direct download link (dl=1 forces Dropbox to download the folder as a zip)
dropbox_url = "https://www.dropbox.com/scl/fo/holcf4x36n2wppjpp0zqp/AEJr6hVXyUnkL68bWbkVbTk/PINECONE_0?rlkey=fxgq6l0dfvsu5321upr3fcpyr&subfolder_nav_tracking=1&st=sgodr14o&dl=1"
zip_filename = "PINECONE_0.zip"
extract_folder = "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/PINECONE_0/pinecone_extracted"

# Ensure the target extraction directory exists
os.makedirs(extract_folder, exist_ok=True)

print("Downloading folder from Dropbox...")
response = requests.get(dropbox_url, stream=True)

if response.status_code == 200:
    # Get total file size from headers if available
    total_size = int(response.headers.get('content-length', 0))
    downloaded_size = 0
    
    # Save the zip file with a progress bar
    with open(zip_filename, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                downloaded_size += len(chunk)
                
                # Calculate and print download percentage
                if total_size > 0:
                    percent = (downloaded_size / total_size) * 100
                    bar_length = int(percent / 2)
                    bar = '█' * bar_length + '-' * (50 - bar_length)
                    print(f"\rDownloading: [{bar}] {percent:.1f}% ({downloaded_size / (1024*1024):.1f} MB)", end="")
                else:
                    # Fallback if Content-Length header is missing
                    print(f"\rDownloading: {downloaded_size / (1024*1024):.1f} MB downloaded...", end="")
    print("\nDownload complete!")

    # 2. Extract the zip file with a progress bar
    print("Extracting files...")
    with zipfile.ZipFile(zip_filename, "r") as zip_ref:
        file_list = zip_ref.namelist()
        total_files = len(file_list)
        
        for index, file in enumerate(file_list, start=1):
            zip_ref.extract(file, extract_folder)
            
            # Calculate and print extraction percentage
            percent = (index / total_files) * 100
            bar_length = int(percent / 2)
            bar = '█' * bar_length + '-' * (50 - bar_length)
            print(f"\rExtracting:  [{bar}] {percent:.1f}% ({index}/{total_files} files)", end="")
            
    print(f"\nFiles extracted successfully to: {os.path.abspath(extract_folder)}")

    # Clean up the zip file
    os.remove(zip_filename)
else:
    print(f"Failed to download. Status code: {response.status_code}")
