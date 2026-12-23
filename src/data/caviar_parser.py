# src/data/caviar_parser.py
import os
import glob
import xml.etree.ElementTree as ET
import pandas as pd

def parse_caviar_xml(xml_path: str, video_id: str) -> pd.DataFrame:
    """Parses a single CAVIAR XML ground truth file into a DataFrame."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    records = []
    for frame in root.findall('frame'):
        frame_id = int(frame.get('number'))
        
        objectlist = frame.find('objectlist')
        if objectlist is None:
            continue
            
        for obj in objectlist.findall('object'):
            person_id = obj.get('id')
            
            # Extract bounding box
            box = obj.find('box')
            if box is None:
                continue
            
            # Extract annotations
            movement = None
            situation = None
            
            hypolist = obj.find('hypothesislist')
            if hypolist is not None:
                hypo = hypolist.find('hypothesis')
                if hypo is not None:
                    mov_node = hypo.find('movement')
                    sit_node = hypo.find('situation')
                    movement = mov_node.text if mov_node is not None else None
                    situation = sit_node.text if sit_node is not None else None
            
            records.append({
                'video_id': video_id,
                'frame_id': frame_id,
                'person_id': person_id,
                'xc': float(box.get('xc')),
                'yc': float(box.get('yc')),
                'w': float(box.get('w')),
                'h': float(box.get('h')),
                'movement': movement,
                'situation': situation
            })
    
    return pd.DataFrame(records)

def load_all_annotations(base_dir: str) -> pd.DataFrame:
    """Scans the base directory for XML files and concatenates them."""
    all_dfs = []
    xml_files = glob.glob(os.path.join(base_dir, '**', '*.xml'), recursive=True)
    
    for xml_path in xml_files:
        # Use the parent folder name as the video_id (e.g., 'Walk1')
        video_id = os.path.basename(os.path.dirname(xml_path))
        df = parse_caviar_xml(xml_path, video_id)
        all_dfs.append(df)
        
    if not all_dfs:
        raise FileNotFoundError(f"No XML files found in {base_dir}. Check your directory structure.")
        
    return pd.concat(all_dfs, ignore_index=True)

if __name__ == "__main__":
    # Point to the raw data directory relative to this script
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'raw', 'caviar'))
    print(f"Scanning for XML files in: {base_dir}")
    
    try:
        df = load_all_annotations(base_dir)
        print(f"Successfully loaded {len(df)} annotations from {df['video_id'].nunique()} sequences.")
        print("\nFirst 5 rows:")
        print(df.head())
    except Exception as e:
        print(f"Error: {e}")