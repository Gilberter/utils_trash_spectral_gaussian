import os

extracted_dir = "/storage/cvail01-disk01/SYNTHETIC_NESPOF_DATA/PINECONE_0/pinecone_extracted"

# Define target views for EACH angle, continuously accumulating views
angle_configs = {
    "0":  {"targets": range(1, 73),    "duplicates": {14, 20, 58}}, # 33 & 34 handled manually below
    "20": {"targets": range(73, 144),  "duplicates": set()},                        
    "40": {"targets": range(144, 216), "duplicates": set()},                        
    "60": {"targets": range(216, 287), "duplicates": set()},                        
    "80": {"targets": range(287, 360), "duplicates": set()}                         
}

def has_valid_hsi_files(folder_path):
    """Checks if a folder contains both a .bin and .hdr file."""
    try:
        files = os.listdir(folder_path)
        has_bin = any(f.endswith('.bin') for f in files)
        has_hdr = any(f.endswith('.hdr') for f in files)
        return has_bin and has_hdr
    except Exception:
        return False

def clean_old_markers(folder_path):
    """Deletes any existing TARGET_NEW_NAME_*.txt files in the folder."""
    for f in os.listdir(folder_path):
        if f.startswith("TARGET_NEW_NAME_") and f.endswith(".txt"):
            os.remove(os.path.join(folder_path, f))

global_total_processed = 0

for angle in sorted(angle_configs.keys(), key=int):
    config = angle_configs[angle]
    target_views = list(config["targets"])
    duplicates = config["duplicates"]
    
    angle_dir = os.path.join(extracted_dir, angle)
    if not os.path.exists(angle_dir):
        print(f"⚠️ Angle directory not found: {angle_dir}")
        continue
        
    print(f"\n=============================================")
    print(f"⚙️ PROCESSING ANGLE {angle}° (Targets: {target_views[0]} to {target_views[-1]})")
    print(f"=============================================")
    
    # --- BUILD THE EXACT SEQUENCE OF NAMES FOR THIS ANGLE ---
    expected_names = []
    for tv in target_views:
        # Special manual handling for the 33/34 cluster in Angle 0
        if angle == "0" and tv == 34:
            continue # Skip 34 here, we build it manually inside 33
            
        expected_names.append(f"view_{tv:05d}")
        
        if angle == "0" and tv == 33:
            # => SEQUENCE: view 33 -> view 34 -> dup 33 -> dup 34
            expected_names.append("view_00034")
            expected_names.append("duplicate_view_00033")
            expected_names.append("duplicate_view_00034")
            
            # (If the sequence was actually view 33 -> dup 33 -> dup 34 -> view 34, 
            #  delete the 3 lines above and uncomment the 3 lines below)
            # expected_names.append("duplicate_view_00033")
            # expected_names.append("duplicate_view_00034")
            # expected_names.append("view_00034")
            
        elif tv in duplicates:
            expected_names.append(f"duplicate_view_{tv:05d}")
    # --------------------------------------------------------

    subdirs = [d for d in os.listdir(angle_dir) if os.path.isdir(os.path.join(angle_dir, d))]
    valid_folders = sorted([d for d in subdirs if has_valid_hsi_files(os.path.join(angle_dir, d))])
    
    # 🧹 CLEANUP PASS: Delete old .txt files before creating new ones
    for f_name in valid_folders:
        clean_old_markers(os.path.join(angle_dir, f_name))
        
    total_folders = len(valid_folders)
    print(f"Found {total_folders} valid HSI folders (Old .txt markers cleared).")
    
    # Process folders against our explicitly built name list
    for folder_idx, new_folder_name in enumerate(expected_names):
        if folder_idx >= total_folders:
            break 
            
        old_folder = valid_folders[folder_idx]
        old_path = os.path.join(angle_dir, old_folder)
        
        marker = "⚠️" if "duplicate" in new_folder_name else "  "
        print(f"  [{folder_idx+1:03d}] {old_folder:<30} ---> NEW MARKER: {marker} {new_folder_name}")
        
        # Create a verification text file inside the folder with its intended name
        marker_file = os.path.join(old_path, f"TARGET_NEW_NAME_{new_folder_name}.txt")
        with open(marker_file, "w") as f:
            f.write(f"Intended new folder name: {new_folder_name}\nOriginal folder name: {old_folder}\nAngle: {angle}\n")
            
        global_total_processed += 1
            
    # Handle leftover folders not accounted for in the sequence
    while folder_idx + 1 < total_folders:
        folder_idx += 1
        extra_old = valid_folders[folder_idx]
        extra_new = f"leftover_extra_{folder_idx}"
        extra_old_path = os.path.join(angle_dir, extra_old)
        
        print(f"  [{folder_idx+1:03d}] {extra_old:<30} ---> NEW MARKER: ❓ {extra_new}")
        
        extra_marker_file = os.path.join(extra_old_path, f"TARGET_NEW_NAME_{extra_new}.txt")
        with open(extra_marker_file, "w") as f:
            f.write(f"Intended new folder name: {extra_new}\nOriginal folder name: {extra_old}\nAngle: {angle}\n")
            
        global_total_processed += 1

print(f"\n---------------------------------------------")
print(f"✅ Cleanup & Check complete! Deleted old markers and created fresh .txt files inside {global_total_processed} folders.")
print("You can now run your RGB conversion script. It will read these files perfectly.")