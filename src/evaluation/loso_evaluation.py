# src/evaluation/loso_evaluation.py
import pandas as pd

def generate_loso_splits(df: pd.DataFrame, video_col: str = 'video_id'):
    """
    Yields (train_idx, test_idx, held_out_video) for each sequence.
    Enforces strict sequence-level isolation.
    """
    videos = df[video_col].unique()
    assert len(videos) == 8, f"Expected 8 sequences, found {len(videos)}."
    
    for held_out_video in videos:
        test_mask = df[video_col] == held_out_video
        train_mask = ~test_mask
        
        # Anti-leakage assertions
        train_videos = set(df.loc[train_mask, video_col].unique())
        test_videos = set(df.loc[test_mask, video_col].unique())
        assert train_videos.isdisjoint(test_videos), f"Leakage detected in {held_out_video} fold!"
        
        train_idx = df.index[train_mask].tolist()
        test_idx = df.index[test_mask].tolist()
        
        yield train_idx, test_idx, held_out_video