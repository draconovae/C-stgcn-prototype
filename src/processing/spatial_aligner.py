"""
Spatiotemporal Aligner Module.
Fuses heterogeneous environmental data (ground stations, ERA5, Sentinel-5P) 
into a unified, time-aligned, station-by-station dataset.
"""

import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class SpatiotemporalAligner:
    def __init__(self):
        pass

    def align_all_sources(self, aq_df: pd.DataFrame, met_df: pd.DataFrame, s5p_df: pd.DataFrame) -> pd.DataFrame:
        """
        Harmonizes and merges ground-level air quality, ERA5 meteorology, and Sentinel-5P columns.
        Ensure exact matching across timestamps and station entities.
        """
        logging.info("Starting spatiotemporal alignment across ground, meteorology, and satellite layers...")

        # Ensure datetime formats match
        aq_df['timestamp'] = pd.to_datetime(aq_df['timestamp'])
        met_df['timestamp'] = pd.to_datetime(met_df['timestamp'])
        s5p_df['timestamp'] = pd.to_datetime(s5p_df['timestamp'])

        # Group and inspect timestamp overlap
        unique_aq_times = set(aq_df['timestamp'].unique())
        unique_met_times = set(met_df['timestamp'].unique())
        common_times = sorted(list(unique_aq_times.intersection(unique_met_times)))

        if not common_times:
            raise ValueError("No overlapping timestamps found between air quality and meteorology datasets.")

        logging.info(f"Aligning over {len(common_times)} overlapping hourly timestamps.")

        # Filter to common time bounds
        aq_filtered = aq_df[aq_df['timestamp'].isin(common_times)].copy()
        met_filtered = met_df[met_df['timestamp'].isin(common_times)].copy()
        s5p_filtered = s5p_df[s5p_df['timestamp'].isin(common_times)].copy()

        # Merge meteorology into station records (ERA5 applies across the study domain)
        merged_df = pd.merge(aq_filtered, met_filtered, on='timestamp', how='left')

        # Merge Sentinel-5P satellite column density proxies
        merged_df = pd.merge(merged_df, s5p_filtered, on='timestamp', how='left')

        # Forward fill any intermittent overpass satellite values, keeping spatial emission proxies active
        merged_df = merged_df.sort_values(by=['station_id', 'timestamp']).reset_index(drop=True)
        merged_df['s5p_no2_column'] = merged_df.groupby('station_id')['s5p_no2_column'].ffill().bfill()
        merged_df['s5p_co_column'] = merged_df.groupby('station_id')['s5p_co_column'].ffill().bfill()

        # Normalize wind vectors for downstream graph and neural processing
        # Ensure wind speed isn't zero to avoid NaNs
        ws = merged_df['wind_speed'].replace(0, 0.1)
        merged_df['wind_u_norm'] = merged_df['wind_u'] / ws
        merged_df['wind_v_norm'] = merged_df['wind_v'] / ws

        # Verify missingness
        missing_counts = merged_df.isnull().sum()
        for col, count in missing_counts.items():
            if count > 0:
                logging.warning(f"Column '{col}' has {count} missing values; filling with median.")
                merged_df[col] = merged_df[col].fillna(merged_df[col].median())

        logging.info(f"Alignment complete. Harmonized dataset contains {len(merged_df)} rows across {merged_df['station_id'].nunique()} stations.")
        return merged_df