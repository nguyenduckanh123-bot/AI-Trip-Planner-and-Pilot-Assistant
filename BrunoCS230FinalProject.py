"""
Name: Nguyen Duc Anh
CS230: Section 4
Data: airport-codes.csv
URL:
Description: This website will have three main functions: customer route planning, pilot emergency route, and dataset explorer, and divided into two main portions, human-coded and AI-coded.
1) The customer route planning will use the Amadeus API to search for flight information based on Customers' Preferences and the Cerebras API to give travel recommendations.
2) The pilot emergency route will use the dataset and the Overpass API to look for nearby airports and potential risky landing spots for pilots in emergencies like medical, technical, low fuel, and extreme weather.
3) The dataset explorer will allow users to learn more about airports around the world in the dataset by using filtering functions, widgets, maps, charts, and pivot tables.
References:
1) https://antigravity.google/download
2) https://developers.amadeus.com
3) https://cloud.cerebras.ai/platform
4) https://docs.python.org/3/library/difflib.html
5) https://rollbar.com/blog/what-is-except-exception-as-e-in-python/
6) https://test.api.amadeus.com/v1/security/oauth2/token
7) https://test.api.amadeus.com/v2/shopping/flight-offers
8) https://api.cerebras.ai/v1
9) https://www.skyscanner.com/
"""
import streamlit as st
import pandas as pd
import numpy as np
import math
from datetime import datetime
import random
import requests
import difflib
import openai
import matplotlib.pyplot as plt
import pydeck as pdk
import time
import folium
from streamlit_folium import st_folium
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()
# -----------------------------------------------------------------------------
# 1. DATA LOADING (HUMAN-CODED)
# Purpose: Load the airport CSV file and clean it up
# -----------------------------------------------------------------------------
@st.cache_data
def load_data():
    """
    Loads airport-codes.csv and prepares it for use.
    Steps:
    1. Read CSV into DataFrame
    2. Parse coordinates from "lat, lon" string into separate columns
    3. Remove rows with missing data
    4. Convert elevation to numeric
    """
    # Error Handling for open data files
    try:
        df = pd.read_csv('airport-codes.csv')
        # Parse coordinates into separate lat/lon columns
        def split_coordinates(coordinates_str): #[COLUMNS]
            try:
                parts = coordinates_str.split(',')
                lat = float(parts[0].strip())
                lon = float(parts[1].strip())
                return lat, lon
            except:
                return None, None
        # Apply parsing to create new columns
        if 'lat' not in df.columns:
            df['lat'], df['lon'] = zip(*df['coordinates'].apply(split_coordinates))
        # Remove rows with missing coordinates
        df = df.dropna(subset=['lat', 'lon'])
        # Convert elevation to numbers, fill missing with 0
        df['elevation_ft'] = pd.to_numeric(df['elevation_ft'], errors='coerce').fillna(0)
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()
# -----------------------------------------------------------------------------
# 2. IATA CODE LOOKUP (HUMAN-CODED)
# Purpose: Convert city names to airport codes ("Boston" → "BOS")
# -----------------------------------------------------------------------------
def get_iata_code(city_name, df):
    """
    Converts a city name or airport name to its 3-letter IATA code.
    Examples:
        "Boston" → "BOS"
        "London" → "LHR"
        "BOS" → "BOS" (already a code)
    """
    if not city_name:
        return None
    # If already a 3-letter code, validate and return
    if len(city_name) == 3 and city_name.upper() in df['iata_code'].values:
        return city_name.upper()
    # Search for city in municipality column (case-insensitive)
    matches = df[
        (df['municipality'].str.contains(city_name, case=False, na=False)) & 
        (df['iata_code'].notna())
    ]
    if matches.empty:
        return None
    # Prefer large airports over small ones
    large = matches[matches['type'] == 'large_airport']
    if not large.empty:
        return large.iloc[0]['iata_code']
    return matches.iloc[0]['iata_code']
# -----------------------------------------------------------------------------
# 3. SUGGESTION HELPER (HUMAN-CODED)
# Purpose: Suggest corrections for typos ("Bston" → "Boston?")
# -----------------------------------------------------------------------------
def suggest_correction(user_input, valid_options, n=3): #[FUNC2P]
    """
    Uses fuzzy string matching to suggest corrections.
    Example:
        suggest_correction("Bston", ["Boston", "Austin", "Houston"])
        → ["Boston"]
    """
    if not user_input or user_input in valid_options:
        return None
    # Check case-insensitive exact match
    matches = [c for c in valid_options if c.lower() == user_input.lower()] #[LISTCOMP]
    if matches:
        return None
    # Find similar strings (60% similarity threshold)
    suggestions = difflib.get_close_matches(user_input, valid_options, n=n, cutoff=0.6)
    return suggestions if suggestions else None
# -----------------------------------------------------------------------------
# 4. DURATION PARSER (AI-CODED)
# Purpose: Convert ISO duration to minutes ("PT5H30M" → 330)
# -----------------------------------------------------------------------------
import re
def parse_duration_to_minutes(duration_str):
    """
    Parses ISO 8601 duration format to total minutes.
    Examples:
        "PT5H30M" → 330 (5 hours * 60 + 30 minutes)
        "PT2H" → 120
        "PT45M" → 45
    """
    hours, minutes = 0, 0
    match = re.match(r'PT(?:(\d+)H)?(?:(\d+)M)?', duration_str)
    if match:
        hours = int(match.group(1)) if match.group(1) else 0
        minutes = int(match.group(2)) if match.group(2) else 0
    return hours * 60 + minutes
def parse_iso_duration(duration_str):
    """Formats duration for display: "PT5H30M" → "5h 30m" """
    match = re.match(r'PT(\d+H)?(\d+M)?', duration_str)
    if not match:
        return duration_str
    return " ".join([m.lower() for m in match.groups() if m])
# -----------------------------------------------------------------------------
# 5. PRIORITY SORTING (HUMAN-CODED)
# Purpose: Sort flights by user preferences (Savings, Time, etc.)
# -----------------------------------------------------------------------------
def sort_flights_by_priority(flights, priorities):
    """
    Sorts flight results based on what the user cares about most.
    Priorities and what they mean:
        - "Savings" → Sort by lowest price
        - "Time" → Sort by shortest flight duration
        - "Leisure" → Prefer direct flights (fewer stops)
        - "Business" → Prefer direct + early morning departures (6-10am)
    If multiple priorities selected, first one has highest weight.
    """
    if not flights or not priorities:
        return flights
    def get_sort_key(flight): #[ITERLOOP] #[SORT]
        # Extract key information from flight
        price = float(flight['price']['total'])
        itinerary = flight['itineraries'][0]
        duration_min = parse_duration_to_minutes(itinerary['duration'])
        stops = len(itinerary['segments']) - 1  # 2 segments = 1 stop
        # Get departure hour (0-23)
        dep_time_str = itinerary['segments'][0]['departure']['at'].split('T')[1][:5]
        dep_hour = int(dep_time_str.split(':')[0])
        # Calculate weighted score (lower = better)
        score = 0
        for i, priority in enumerate(priorities):
            # Earlier priorities get higher weight
            weight = 1000 ** (len(priorities) - i)
            if priority == "Savings":
                score += price * weight
            elif priority == "Time":
                score += duration_min * weight
            elif priority == "Leisure":
                # Fewer stops is better, then shorter duration
                score += (stops * 1000 + duration_min) * weight
            elif priority == "Business":
                # Direct flights + early morning (6-10am) preferred
                early_morning_bonus = 0 if 6 <= dep_hour <= 10 else 100
                score += (stops * 1000 + early_morning_bonus + price / 100) * weight
        return score
    return sorted(flights, key=get_sort_key)
# -----------------------------------------------------------------------------
# 6. BASIC CHARTS (HUMAN-CODED)
# Purpose: Generate simple visualizations
# -----------------------------------------------------------------------------
def create_country_bar_chart(df, top_n=10, type_filter=None): #[FILTER2] #[MAXMIN] #[FUNC2P]
    """
    Creates a bar chart of airports by country.
    Parameters:
        df: Airport DataFrame
        top_n: How many countries to show
        type_filter: List of airport types to include (or None for all)
    """
    if type_filter:
        chart_df = df[df['type'].isin(type_filter)]
    else:
        chart_df = df
    country_counts = chart_df['iso_country'].value_counts().head(top_n)
    return country_counts
def create_type_pie_chart(df):
    """
    Creates a pie chart of airport types with percentages in legend.
    Returns: matplotlib figure object
    """
    type_counts = df['type'].value_counts()
    total = type_counts.sum()
    # Create labels with percentages
    labels = [f"{name} ({val/total:.1%})" for name, val in zip(type_counts.index, type_counts.values)]
    fig, ax = plt.subplots(figsize=(6, 4))
    wedges, _ = ax.pie(type_counts, labels=None, startangle=90)
    ax.axis('equal')
    ax.legend(wedges, labels, title="Airport Types", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
    return fig
# -----------------------------------------------------------------------------
# 7. PIVOT TABLE HELPER (HUMAN-CODED)
# Purpose: Create summary tables grouping airports by different attributes
# -----------------------------------------------------------------------------
def create_pivot_table(df, group_by, value_col, agg_func): #[PIVOTTABLE]
    """
    Creates a pivot table summarizing airport data.
    Parameters:
        df: Airport DataFrame
        group_by: Column to group by (e.g., 'iso_country', 'type')
        value_col: Column to aggregate (e.g., 'ident', 'elevation_ft')
        agg_func: Aggregation function ('count', 'mean', 'max')
    Examples:
        - Group by country, count airports: create_pivot_table(df, 'iso_country', 'ident', 'count')
        - Group by type, average elevation: create_pivot_table(df, 'type', 'elevation_ft', 'mean')
    """
    try:
        pivot = pd.pivot_table(
            df, 
            index=group_by,      # Rows
            values=value_col,   # What to aggregate
            aggfunc=agg_func    # How to aggregate
        )
        return pivot
    except Exception as e:
        return f"Error: {e}"
# -----------------------------------------------------------------------------
# 8. HAVERSINE DISTANCE (Math/Trigonometry) (AI-CODED)
# -----------------------------------------------------------------------------
def haversine(lat1, lon1, lat2, lon2):
    """Calculate distance between two points on Earth using haversine formula."""
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    r = 3956
    return c * r
def find_nearest_airports(df, user_lat, user_lon, k=5, airport_type_filter=None):
    """Find K nearest airports using vectorized haversine."""
    if df.empty: return pd.DataFrame()
    R = 3956
    lat1, lon1 = np.radians(user_lat), np.radians(user_lon)
    lat2, lon2 = np.radians(df['lat']), np.radians(df['lon'])
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    dist = R * c
    temp_df = df.copy()
    temp_df['distance'] = dist
    if airport_type_filter:
        temp_df = temp_df[temp_df['type'].isin(airport_type_filter)]
    return temp_df.sort_values('distance').head(k)
# -----------------------------------------------------------------------------
# 9. EXTERNAL APIs (Amadeus, OpenStreetMap, AI) (AI-CODED)
# -----------------------------------------------------------------------------
def get_risky_objects_osm(lat, lon, radius=3000):
    """Queries OpenStreetMap for highways and water bodies near a location."""
    overpass_url = "http://overpass-api.de/api/interpreter"
    overpass_query = f"""[out:json];(way["highway"~"motorway|trunk|primary"](around:{radius},{lat},{lon});way["natural"="water"](around:{radius},{lat},{lon}););out geom;"""
    try:
        response = requests.get(overpass_url, params={'data': overpass_query}, timeout=15)
        if response.status_code != 200: return []
        data = response.json()
        risky_spots = []
        for element in data.get('elements', []):
            tags = element.get('tags', {})
            name = tags.get('name', 'Unnamed')
            spot_type = f"Highway ({tags['highway']})" if 'highway' in tags else (f"Water ({tags['natural']})" if 'natural' in tags else "Obstacle")
            if 'geometry' in element and element['geometry']:
                pt = element['geometry'][0]
                risky_spots.append({"name": name, "lat": pt['lat'], "lon": pt['lon'], "type": spot_type})
        return risky_spots[:10]  # Return up to 10, user selection will slice further
    except:
        return []
def search_flights_amadeus(api_key, api_secret, origin, dest, date, max_ops, return_date=None, layover_code=None):
    """Calls Amadeus API to search for flights with client-side filtering."""
    try:
        if len(origin) != 3 or len(dest) != 3: return "ERROR: Requires 3-letter IATA codes."
        auth_url = "https://test.api.amadeus.com/v1/security/oauth2/token"
        auth_data = {"grant_type": "client_credentials", "client_id": api_key, "client_secret": api_secret}
        if not api_key or not api_secret: return "ERROR: Missing API Keys."
        token_res = requests.post(auth_url, data=auth_data, timeout=30)
        if token_res.status_code != 200: return f"AUTH ERROR: {token_res.status_code}"
        token = token_res.json().get("access_token")
        search_url = "https://test.api.amadeus.com/v2/shopping/flight-offers"
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        params = {"originLocationCode": origin.upper(), "destinationLocationCode": dest.upper(), "departureDate": date.strftime("%Y-%m-%d"), "adults": 1, "max": 20}
        if max_ops == 0: params["nonStop"] = "true"
        if return_date: params["returnDate"] = return_date.strftime("%Y-%m-%d")
        search_res = requests.get(search_url, headers=headers, params=params, timeout=30)
        if search_res.status_code != 200: return f"SEARCH ERROR: {search_res.status_code} - {search_res.text[:200]}"
        data = search_res.json().get("data", [])
        # Client-side filtering
        filtered = []
        for flight in data:
            segments = flight['itineraries'][0]['segments']
            stops = len(segments) - 1
            if max_ops > 0 and stops > max_ops: continue
            if layover_code:
                has_layover = any(seg['arrival']['iataCode'] == layover_code for seg in segments[:-1])
                if not has_layover: continue
            filtered.append(flight)
        return filtered
    except requests.exceptions.Timeout:
        return "TIMEOUT: API took too long."
    except Exception as e:
        return f"ERROR: {str(e)}"
def get_ai_response(api_key, system_prompt, user_prompt, model_name="llama-3.3-70b"):
    """Gets AI response from Cerebras with retry logic."""
    if not api_key: return None
    for attempt in range(4):
        try:
            client = openai.OpenAI(api_key=api_key, base_url="https://api.cerebras.ai/v1")
            response = client.chat.completions.create(model=model_name, messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}])
            return response.choices[0].message.content
        except:
            if attempt < 3: time.sleep(1 * (2 ** attempt))
    return None
# -----------------------------------------------------------------------------
# 10. UI RENDERERS (Complex Streamlit Components) (PARTIAL HUMAN-CODED)
# -----------------------------------------------------------------------------
def render_flight_card(flight, index): #(AI-CODED)
    """Renders a flight result as a styled card."""
    price = flight['price']['total']
    currency = flight['price']['currency']
    first_itinerary = flight['itineraries'][0]
    carrier_code = first_itinerary['segments'][0]['carrierCode']
    with st.container(border=True):
        col_main, col_details, col_price = st.columns([2, 4, 2])
        with col_main:
            st.write(f"**Airline**: {carrier_code}")
            if index == 0: st.success("Best Option")
        with col_details:
            for i, itinerary in enumerate(flight['itineraries']):
                direction = "Outbound" if i == 0 else "Return"
                duration = parse_iso_duration(itinerary['duration'])
                st.write(f"**{direction}** ({duration})")
                for segment in itinerary['segments']:
                    dep, arr = segment['departure']['iataCode'], segment['arrival']['iataCode']
                    dep_t, arr_t = segment['departure']['at'].split('T')[1][:5], segment['arrival']['at'].split('T')[1][:5]
                    flight_num = f"{segment['carrierCode']}{segment['number']}"
                    st.text(f"[{flight_num}] {dep} ({dep_t}) ➝ {arr} ({arr_t})")
                st.write("---")
        with col_price:
            st.metric(label="Price", value=f"${price}", delta=currency)
            dep_code = first_itinerary['segments'][0]['departure']['iataCode'].lower()
            arr_code = first_itinerary['segments'][-1]['arrival']['iataCode'].lower()
            dep_date = first_itinerary['segments'][0]['departure']['at'].split('T')[0].replace('-', '')
            # Skyscanner deep link format: /flights/{origin}/{dest}/{yymmdd}/
            link_url = f"https://www.skyscanner.com/transport/flights/{dep_code}/{arr_code}/{dep_date[2:]}/"
            st.link_button("Book on Skyscanner", link_url)
def render_dataset_explorer(df): #(HUMAN-CODED)
    """Renders the Dataset Explorer tab with charts and search tools."""
    st.header("📊 Airport Dataset Explorer") #[ST3]
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Airports", len(df))
    col2.metric("Countries", df['iso_country'].nunique())
    col3.metric("Avg Elevation", f"{int(df['elevation_ft'].mean())} ft")
    st.caption("Distribution by Country")
    cd_col1, cd_col2 = st.columns(2)
    with cd_col1: top_n_c = st.slider("Top N Countries", 5, 50, 10, key="country_slider") #[ST2]
    with cd_col2: chart_type_filter = st.multiselect("Filter Types", df['type'].unique(), default=['large_airport', 'medium_airport'], key="chart_filter") #[ST1]
    country_counts = create_country_bar_chart(df, top_n_c, chart_type_filter)
    st.bar_chart(country_counts) #[CHART1]
    st.divider()
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        st.subheader("3D Elevation Map")
        min_elev = st.slider("Min Elevation (ft)", 0, 15000, 0) #[ST2]
        default_types = [t for t in ['large_airport', 'medium_airport'] if t in df['type'].unique()]
        type_filter = st.multiselect("Airport Type", df['type'].unique(), default=default_types if default_types else None)
    map_df = df[(df['type'].isin(type_filter)) & (df['elevation_ft'] >= min_elev)]
    if len(map_df) > 2000: st.warning(f"Too many points ({len(map_df)}). Filter to < 2000.")
    else:
        st.caption(f"Showing {len(map_df)} airports")
        st.pydeck_chart(pdk.Deck(map_style=None, initial_view_state=pdk.ViewState(latitude=40, longitude=-95, zoom=3, pitch=50),
            layers=[pdk.Layer('ColumnLayer', data=map_df, get_position='[lon, lat]', get_elevation='elevation_ft', elevation_scale=50, radius=20000, get_fill_color=[180, 0, 200, 140], pickable=True)],
            tooltip={"html": "<b>{name}</b><br/>Elevation: {elevation_ft} ft"}))
    with g_col2:
        st.subheader("Airport Types")
        fig = create_type_pie_chart(df)
        st.pyplot(fig)  #[CHART2]
    st.divider()
    st.subheader("Search & Research")
    rc1, rc2 = st.columns(2)
    with rc1:
        st.caption("📍 Nearby Researcher")
        research_lat = st.number_input("Lat", value=42.3601, format="%.4f")
        research_lon = st.number_input("Lon", value=-71.0589, format="%.4f")
        if st.button("Find Nearby"):
            res = find_nearest_airports(df, research_lat, research_lon, k=5)
            if not res.empty:
                res = res.rename(columns={'distance': 'Distance (Miles)'})
                st.dataframe(res[['name', 'type', 'Distance (Miles)', 'iata_code']], hide_index=True)
            else: st.warning("No airports found.")
    with rc2:
        st.caption("🏙️ City Search")
        city_search = st.text_input("Enter City")
        if city_search:
            valid_cities = df['municipality'].dropna().unique().tolist() #[FILTER1]
            city_results = df[df['municipality'].str.contains(city_search, case=False, na=False)]
            if city_results.empty:
                st.warning("No airports found.")
                suggestion = suggest_correction(city_search, valid_cities)
                if suggestion: st.info(f"Did you mean: {', '.join(suggestion)}?")
            else:
                st.success(f"Found {len(city_results)} airports.")
                st.dataframe(city_results[['name', 'iata_code', 'type']].head(5), hide_index=True)
    st.divider()
    st.subheader("Pivot Table")
    pv_c1, pv_c2, pv_c3 = st.columns(3)
    with pv_c1: pivot_index = st.selectbox("Group By", ['iso_country', 'type', 'continent'])
    with pv_c2: pivot_value = st.selectbox("Value", ['ident', 'elevation_ft'])
    with pv_c3: pivot_agg = st.selectbox("Func", ['count', 'mean', 'max'])
    if st.button("Generate Table"):
        result = create_pivot_table(df, pivot_index, pivot_value, pivot_agg)
        if isinstance(result, str):  # Error message
            st.error(result)
        else:
            st.dataframe(result)
# =============================================================================
# 11. Main App (PARTIAL HUMAN-CODED)
# =============================================================================
# Load data
df = load_data()
# Sidebar
with st.sidebar:
    st.header("Settings")
    openai_api_key = st.text_input("Cerebras API Key", value=os.getenv("CEREBRAS_API_KEY", ""), type="password")
    selected_model = st.selectbox("AI Model", ["llama-3.3-70b", "llama3.1-70b", "llama3.1-8b"])
    st.divider()
    st.subheader("Amadeus API")
    amadeus_key = st.text_input("API Key", value=os.getenv("AMADEUS_API_KEY", ""), type="password")
    amadeus_secret = st.text_input("API Secret", value=os.getenv("AMADEUS_API_SECRET", ""), type="password")
# Main UI
st.title("✈️ AI Flight Assistant & Data Explorer")
tab_customer, tab_pilot, tab_data = st.tabs(["Customer Trip Planner", "Pilot Emergency Mode", "Dataset Explorer"])
# Tab 1: Customer
with tab_customer:
    st.header("Plan Your Trip")
    c1, c2 = st.columns(2)
    with c1:
        origin_input = st.text_input("Origin City/Airport")
        if st.checkbox("Find Nearest (Simulated Boston)"):
            nearest = find_nearest_airports(df, 42.36, -71.05, k=1, airport_type_filter=['large_airport'])
            if not nearest.empty: origin_input = nearest.iloc[0]['name']; st.success(f"Located: {origin_input}")
    with c2: dest_input = st.text_input("Destination")
    d_col1, d_col2 = st.columns(2)
    with d_col1: dept_date = st.date_input("Departure Date", datetime.today())
    with d_col2:
        return_trip = st.checkbox("Return Trip?")
        ret_date = st.date_input("Return Date", datetime.today()) if return_trip else None
    stops = st.number_input("Max Stops", 0, 3, 0)
    layover = st.text_input("Preferred Layover City") if stops > 0 else None
    priorities = st.multiselect("Priorities", ["Time", "Savings", "Leisure", "Business"])
    if st.button("Plan Trip"):
        # Date validation - must be tomorrow or later
        from datetime import date
        if dept_date <= date.today():
            st.error("⚠️ Please select a future date. Flights cannot be booked for today or past dates.")
        elif return_trip and ret_date and ret_date <= dept_date:
            st.error("⚠️ Return date must be after departure date.")
        elif not origin_input or not dest_input:
            st.error("Enter both origin and destination")
        else:
            valid_cities = df['municipality'].dropna().unique().tolist()
            origin_suggestion = suggest_correction(origin_input, valid_cities) #[FUNCCALL2]
            dest_suggestion = suggest_correction(dest_input, valid_cities) #[FUNCCALL2]
            if layer_sugg := (suggest_correction(layover, valid_cities) if layover else None): #[FUNCCALL2]
                 st.info(f"Layover '{layover}' unmatched. Did you mean: {', '.join(layer_sugg)}?")
            if origin_suggestion: 
                st.warning(f"Origin not found. Did you mean: {', '.join(origin_suggestion)}?")
            elif dest_suggestion: 
                st.warning(f"Destination not found. Did you mean: {', '.join(dest_suggestion)}?")
            else:
                with st.spinner("Analyzing..."):
                    ai_risk = get_ai_response(openai_api_key, "You are a flight risk analyst.", f"Route: {origin_input} to {dest_input}.", selected_model)
                    st.subheader("⚠️ Intelligence Report")
                    st.write(ai_risk if ai_risk else "Route is clear.")
                    st.subheader("✈️ Flight Options")
                    amadeus_results, amadeus_error = None, None
                    origin_code = get_iata_code(origin_input, df)
                    dest_code = get_iata_code(dest_input, df)
                if not origin_code: st.error(f"Could not convert '{origin_input}' to IATA code.")
                elif not dest_code: st.error(f"Could not convert '{dest_input}' to IATA code.")
                else:
                    layover_code = get_iata_code(layover, df) if layover else None
                    if layover and not layover_code: st.warning(f"Could not convert layover '{layover}'.")
                    if amadeus_key and amadeus_secret:
                        with st.spinner(f"Connecting to Amadeus ({origin_code} → {dest_code})..."):
                            res = search_flights_amadeus(amadeus_key, amadeus_secret, origin_code, dest_code, dept_date, max_ops=stops, return_date=ret_date, layover_code=layover_code)
                            if isinstance(res, list): amadeus_results = res
                            else: amadeus_error = res
                if amadeus_results:
                    st.success("✅ Real-time data from Amadeus")
                    st.subheader("Top Flights")
                    st.caption("*Prices shown are indicative. Click 'Book on Skyscanner' to compare final prices.*")
                    sorted_results = sort_flights_by_priority(amadeus_results, priorities)
                    seen, count = set(), 0
                    for idx, flight in enumerate(sorted_results):
                        first_seg = flight['itineraries'][0]['segments'][0]
                        key = f"{first_seg['carrierCode']}{first_seg['number']}_{first_seg['departure']['at']}"
                        if key not in seen: render_flight_card(flight, idx); seen.add(key); count += 1
                    if count == 0 and amadeus_results: st.warning("All flights filtered as duplicates.")
                else:
                    if amadeus_key and amadeus_secret:
                         if isinstance(amadeus_results, list) and len(amadeus_results) == 0:
                             st.warning(f"No {'DIRECT' if stops == 0 else f'{stops}-STOP'} flights found. Here are some AI-estimated options:")
                         elif amadeus_error: st.warning(f"API Error: {amadeus_error}. Here are some AI-estimated options:")
                    flight_prompt = f"Find 3 flights from {origin_input} to {dest_input}. Date: {dept_date}. Max Stops: {stops}."
                    with st.spinner("AI Researching..."):
                        ai_flights = get_ai_response(openai_api_key, "You are a travel agent.", flight_prompt, selected_model)
                    if ai_flights: st.markdown(ai_flights)
                    else:
                        for i in range(3): st.metric(f"Option {i+1}", f"${random.randint(200, 900)}"); st.caption("Simulated")
# Tab 2: Pilot
with tab_pilot:
    st.header("🚨 Emergency Route Planner")
    col1, col2 = st.columns(2)
    with col1:
        lat_in = st.number_input("Lat", value=40.7128, format="%.4f")
        lon_in = st.number_input("Lon", value=-74.0060, format="%.4f")
        emergency_type = st.selectbox("Situation", ["Medical", "Technical", "Weather"])
    with col2:
        ac_type = st.selectbox("Aircraft", ["Cessna 172", "Boeing 737", "Helicopter"])
        fuel_hrs = st.number_input("Fuel (Hours)", value=1.0)
        speed = st.number_input("Speed (mph)", value=150)
        num_risky_spots = st.number_input("Risky Spots to Show", min_value=1, max_value=10, value=3)
    if st.button("Find Emergency Landing"):
        range_miles = fuel_hrs * speed
        filters = ['small_airport', 'medium_airport', 'large_airport']
        if "Boeing" in ac_type: filters = ['large_airport', 'medium_airport']
        if "Helicopter" in ac_type: filters.append('heliport')
        candidates = find_nearest_airports(df, lat_in, lon_in, k=20, airport_type_filter=filters)
        reachable = candidates[candidates['distance'] <= range_miles]
        st.session_state['emergency_results'] = {'reachable': reachable, 'emergency_type': emergency_type, 'ac_type': ac_type, 'user_lat': lat_in, 'user_lon': lon_in, 'num_risky_spots': num_risky_spots}
        # Clear cached risky spots when new search is triggered
        if 'risky_spots' in st.session_state: del st.session_state['risky_spots']
        if 'ai_advice' in st.session_state: del st.session_state['ai_advice']
    if 'emergency_results' in st.session_state:
        res = st.session_state['emergency_results']
        reachable = res['reachable']
        if reachable.empty: st.error("CRITICAL: No airports in range.")
        else:
            st.success(f"Found {len(reachable)} viable airports.")
            if 'ai_advice' not in st.session_state:
                 st.session_state['ai_advice'] = get_ai_response(openai_api_key, "You are ATC.", f"Emergency: {res['emergency_type']}. Options: {reachable['name'].tolist()[:5]}", selected_model)
            if st.session_state.get('ai_advice'): st.info(f"**ATC:** {st.session_state['ai_advice']}")
            # Cache risky spots to prevent reloading on every interaction
            if 'risky_spots' not in st.session_state:
                # Technical: Show highways (emergency runways) and water (avoid)
                # Weather: Show highways (emergency runways) only - exclude water
                if res['emergency_type'] == "Technical":
                    st.session_state['risky_spots'] = get_risky_objects_osm(res['user_lat'], res['user_lon'])
                elif res['emergency_type'] == "Weather":
                    all_spots = get_risky_objects_osm(res['user_lat'], res['user_lon'])
                    # Filter out water bodies - keep only highways as potential landing spots
                    st.session_state['risky_spots'] = [s for s in all_spots if 'Highway' in s.get('type', '')]
                else:
                    st.session_state['risky_spots'] = []
            risky_spots = st.session_state['risky_spots'][:res.get('num_risky_spots', 3)]
            if risky_spots:
                if res['emergency_type'] == "Weather":
                    st.info(f"Found {len(risky_spots)} potential emergency landing spots (highways).")
                else:
                    st.warning(f"Found {len(risky_spots)} risky spots.")
            m = folium.Map(location=[res['user_lat'], res['user_lon']], zoom_start=11) #(HUMAN-CODED) #[MAP]
            folium.Marker([res['user_lat'], res['user_lon']], icon=folium.Icon(color='red', icon='user', prefix='fa')).add_to(m) #(HUMAN-CODED) #[MAP]
            for _, row in reachable.iterrows(): folium.Marker([row['lat'], row['lon']], popup=f"{row['name']}", icon=folium.Icon(color='blue', icon='plane', prefix='fa')).add_to(m)
            for spot in risky_spots: folium.Marker([spot['lat'], spot['lon']], popup=f"RISKY: {spot['name']}", icon=folium.Icon(color='orange', icon='exclamation-triangle', prefix='fa')).add_to(m)
            st_folium(m, width=700, height=500, returned_objects=[])
# Tab 3: Dataset Explorer
with tab_data:
    render_dataset_explorer(df)