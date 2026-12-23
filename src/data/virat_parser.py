# src/data/virat_parser.py
import os
import glob
import pandas as pd

def parse_virat_annotation(txt_path: str, video_id: str) -> pd.DataFrame:
    """
    Parses a single VIRAT .objects.txt file into a standard schema.
    VIRAT Object Types: 1 = Person
    """
    records = []
    
    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
                
            obj_id = parts[0]
            frame_id = int(parts[2])
            x = float(parts[3])
            y = float(parts[4])
            w = float(parts[5])
            h = float(parts[6])
            obj_type = int(parts[7])
            
            # Filter strictly for Persons (type == 1)
            if obj_type == 1:
                # Convert top-left (x, y) to center coordinates (xc, yc)
                xc = x + (w / 2.0)
                yc = y + (h / 2.0)
                
                records.append({
                    'video_id': video_id,
                    'frame_id': frame_id,
                    'person_id': obj_id,
                    'xc': xc,
                    'yc': yc,
                    'w': w,
                    'h': h,
                    'movement': None,
                    'situation': 'moving'  # Baseline label for outdoor pedestrians
                })
                
    return pd.DataFrame(records)

def load_all_virat_annotations(base_dir: str) -> pd.DataFrame:
    """Scans for VIRAT object text files and extracts data."""
    all_dfs = []
    # Search for any text file containing 'viratdata.objects'
    txt_files = glob.glob(os.path.join(base_dir, '**', '*viratdata.objects*'), recursive=True)
    
    for txt_path in txt_files:
        filename = os.path.basename(txt_path)
        
        # Match annotation back to the corresponding video prefix
        # e.g., VIRAT_S_000200_06_001693_001824.viratdata.objects.txt -> VIRAT_S_000200_06_001693_001824
        video_id = filename.split('.viratdata')[0]
        
        df = parse_virat_annotation(txt_path, video_id)
        if not df.empty:
            all_dfs.append(df)
            
    if not all_dfs:
        raise FileNotFoundError(f"No valid VIRAT annotation files found in {base_dir}")
        
    return pd.concat(all_dfs, ignore_index=True)

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'raw', 'virat'))
    print(f"Scanning VIRAT annotations in: {base_dir}")
    try:
        df = load_all_virat_annotations(base_dir)
        print(f"\n[SUCCESS] Loaded {len(df)} pedestrian bounding boxes!")
        print(f"Unique tracked video sequences found: {df['video_id'].unique().tolist()}")
        print("\nData Sample:")
        print(df.head())
    except Exception as e:
        print(f"Extraction failed: {e}")