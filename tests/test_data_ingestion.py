"""
Unit Tests for Data Ingestion and Spatiotemporal Alignment.
Verifies OpenAQ ground air-quality ingestion, ERA5 meteorological physics,
Sentinel-5P tropospheric column generation, and multi-source alignment.
"""

import os
import tempfile
import unittest
import pandas as pd
import numpy as np

from src.data_ingestion.openaq_client import OpenAQClient
from src.data_ingestion.cds_era5_client import CDSERA5Client
from src.data_ingestion.s5p_downloader import Sentinel5PDownloader
from src.processing.spatial_aligner import SpatiotemporalAligner


class TestDataIngestion(unittest.TestCase):
    def setUp(self):
        self.start_date = "2024-11-01"
        self.end_date = "2024-11-02"
        self.lat_min, self.lat_max = 28.40, 28.90
        self.lon_min, self.lon_max = 76.85, 77.50

        self.stations_df = pd.DataFrame([
            {
                "station_id": "ST01",
                "station_name": "Anand Vihar",
                "station_type": "Industrial",
                "lat": 28.647,
                "lon": 77.316,
                "base_traffic_weight": 0.9,
                "base_industrial_weight": 1.0,
            },
            {
                "station_id": "ST02",
                "station_name": "R.K. Puram",
                "station_type": "Residential",
                "lat": 28.565,
                "lon": 77.186,
                "base_traffic_weight": 0.5,
                "base_industrial_weight": 0.2,
            },
        ])

        self.tmp_dir = tempfile.TemporaryDirectory()
        self.station_csv = os.path.join(self.tmp_dir.name, "station_directory.csv")
        self.stations_df.to_csv(self.station_csv, index=False)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_openaq_ingestion_schema_and_values(self):
        client = OpenAQClient(api_key="")
        df = client.fetch_station_data(self.station_csv, self.start_date, self.end_date)

        expected_cols = {
            "timestamp",
            "station_id",
            "station_name",
            "station_type",
            "lat",
            "lon",
            "pm25",
            "traffic_proxy",
            "industrial_proxy",
        }
        self.assertTrue(expected_cols.issubset(set(df.columns)))
        self.assertEqual(len(df), len(self.stations_df) * 48)
        self.assertTrue(np.all(df["pm25"].values > 0.0))
        self.assertFalse(df["pm25"].isnull().any())

    def test_era5_meteorology_physical_bounds(self):
        client = CDSERA5Client(api_url="", api_key="")
        met_df = client.fetch_meteorology(
            self.lat_min,
            self.lat_max,
            self.lon_min,
            self.lon_max,
            self.start_date,
            self.end_date,
            output_dir=os.path.join(self.tmp_dir.name, "era5"),
        )

        expected_cols = {"timestamp", "wind_u", "wind_v", "pblh", "temp", "precip", "wind_speed", "wind_dir"}
        self.assertTrue(expected_cols.issubset(set(met_df.columns)))
        self.assertEqual(len(met_df), 48)
        self.assertTrue(np.all(met_df["pblh"].values >= 100.0))
        self.assertTrue(np.all(met_df["wind_speed"].values > 0.0))

    def test_s5p_column_ingestion(self):
        downloader = Sentinel5PDownloader(cache_dir=os.path.join(self.tmp_dir.name, "s5p"))
        s5p_df = downloader.fetch_s5p_columns(
            self.lat_min,
            self.lat_max,
            self.lon_min,
            self.lon_max,
            self.start_date,
            self.end_date,
        )

        expected_cols = {"timestamp", "s5p_no2_column", "s5p_co_column", "qa_value", "overpass_valid"}
        self.assertTrue(expected_cols.issubset(set(s5p_df.columns)))
        self.assertEqual(len(s5p_df), 48)
        self.assertTrue(np.all(s5p_df["s5p_no2_column"].values > 0.0))
        self.assertIn(1, s5p_df["overpass_valid"].unique())

    def test_spatiotemporal_alignment(self):
        aq_df = OpenAQClient(api_key="").fetch_station_data(self.station_csv, self.start_date, self.end_date)
        met_df = CDSERA5Client().fetch_meteorology(
            self.lat_min,
            self.lat_max,
            self.lon_min,
            self.lon_max,
            self.start_date,
            self.end_date,
            output_dir=os.path.join(self.tmp_dir.name, "era5"),
        )
        s5p_df = Sentinel5PDownloader(cache_dir=os.path.join(self.tmp_dir.name, "s5p")).fetch_s5p_columns(
            self.lat_min,
            self.lat_max,
            self.lon_min,
            self.lon_max,
            self.start_date,
            self.end_date,
        )

        aligner = SpatiotemporalAligner()
        aligned = aligner.align_all_sources(aq_df, met_df, s5p_df)

        self.assertEqual(len(aligned), len(self.stations_df) * 48)
        self.assertIn("wind_u_norm", aligned.columns)
        self.assertIn("wind_v_norm", aligned.columns)
        self.assertEqual(aligned.isnull().sum().sum(), 0)


if __name__ == "__main__":
    unittest.main()