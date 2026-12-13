"""
Geospatial Map Component for Policy Simulations.
Renders interactive Folium maps with administrative zone overlays,
wind vectors, and station treatment effects.
"""

import folium
from folium.plugins import MarkerCluster
import pandas as pd
import numpy as np
import json
import os

def render_intervention_map(summary_df: pd.DataFrame, geojson_path: str = "data/metadata/administrative_zones.geojson"):
    """
    Renders a Folium map centered on Delhi-NCR displaying stations,
    treatment effect circles, and administrative zone bounds.
    """
    center_lat = 28.64
    center_lon = 77.18
    
    m = folium.Map(location=[center_lat, center_lon], zoom_start=10, tiles="CartoDB positron")
    
    # 1. Overlay Administrative Zones if present
    if os.path.exists(geojson_path):
        try:
            with open(geojson_path, 'r') as f:
                zones_data = json.load(f)
            
            folium.GeoJson(
                zones_data,
                name="Administrative Zones",
                style_function=lambda x: {
                    'fillColor': '#3182bd',
                    'color': '#1f77b4',
                    'weight': 1.5,
                    'fillOpacity': 0.15
                },
                tooltip=folium.GeoJsonTooltip(fields=['zone_name', 'zone_id'], aliases=['Zone:', 'ID:'])
            ).add_to(m)
        except Exception:
            pass

    # 2. Add Station Markers with color gradient indicating reduction magnitude
    for _, row in summary_df.iterrows():
        reduction = row["ITE_Reduction"]  # Negative value represents reduction
        pct = row["Pct_Reduction"]
        
        # Color scale based on reduction strength (dark green for large reductions, yellow/orange for minor)
        if reduction < -15:
            color = "#005a32" # Dark green
        elif reduction < -8:
            color = "#238b45" # Forest green
        elif reduction < -4:
            color = "#74c476" # Green
        else:
            color = "#bae4b3" # Light green
            
        popup_html = f"""
        <div style="font-family: Arial, sans-serif; font-size: 12px; width: 220px;">
            <b>{row['station_name']}</b><br/>
            Type: {row['station_type']}<br/>
            <hr style="margin: 5px 0;"/>
            Factual PM2.5: <b>{row['Factual_PM25']:.1f} µg/m³</b><br/>
            Counterfactual PM2.5: <b>{row['Counterfactual_PM25']:.1f} µg/m³</b><br/>
            Reduction (ITE): <b style="color: green;">{reduction:.1f} µg/m³ ({pct:.1f}%)</b>
        </div>
        """
        
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=8 + min(12, abs(reduction) * 0.4),
            popup=folium.Popup(popup_html, max_width=250),
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            weight=1.5,
            tooltip=f"{row['station_name']}: {reduction:.1f} µg/m³"
        ).add_to(m)

    folium.LayerControl().add_to(m)
    return m