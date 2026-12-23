# src/data/caviar_state_mapping.py
import pandas as pd
def map_caviar_state(situation: str) -> str:
    """
    Maps the raw CAVIAR situation string to our locked project ontology.
    """
    if pd.isna(situation):
        return "UNKNOWN"
        
    situation = str(situation).lower().strip()
    
    if situation in {"moving", "browsing"}:
        return "ACTIVE"
    if situation == "inactive":
        return "IDLE"
        
    return "UNKNOWN"