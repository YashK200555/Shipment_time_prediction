
import streamlit as st
import streamlit.components.v1 as components

import json
import pandas as pd
import numpy as np
import joblib
import folium
import re
import requests

import plotly.express as px
import plotly.graph_objects as go

from geopy.geocoders import Nominatim
from datetime import date, timedelta


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="India Smart Logistics",
    page_icon="🚚",
    layout="wide"
)


# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #102a43, #176b87);
    padding: 45px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 42px;
}

.hero p {
    color: #e2f3f8;
    font-size: 18px;
}

.section-title {
    font-size: 29px;
    font-weight: 700;
    color: #15324b;
    margin-top: 35px;
}

.info-card {
    background: white;
    padding: 22px;
    border-radius: 13px;
    border: 1px solid #e4eaf0;
    min-height: 150px;
}

.result-card {
    background: linear-gradient(120deg, #15324b, #176b87);
    padding: 28px;
    border-radius: 15px;
    color: white;
    text-align: center;
}

.result-card h1 {
    color: white;
    font-size: 42px;
}

.result-card p {
    color: #e2f3f8;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD DATA AND MODEL
# ==========================================

@st.cache_resource
def load_model():

    bundle = joblib.load(
        "models/delivery_time_model.pkl"
    )

    return bundle


@st.cache_data
def load_data():

    df = pd.read_csv(
        "dataset/india_trips.csv"
    )

    df["trip_creation_time"] = pd.to_datetime(
        df["trip_creation_time"],
        errors="coerce"
    )

    return df


try:

    bundle = load_model()
    df = load_data()

    model = bundle["model"]
    model_name = bundle["model_name"]

except Exception as e:

    st.error(f"Unable to load project files: {e}")

    st.info(
        "Check that the models and dataset folders "
        "contain the required files."
    )

    st.stop()


# ==========================================
# 4. DATA PREPARATION FOR ANALYTICS
# ==========================================

df = df.dropna(
    subset=[
        "actual_time_hours",
        "estimated_time_hours",
        "trip_creation_time"
    ]
).copy()


df["Trip Performance"] = np.where(
    df["actual_time_minutes"] >
    df["estimated_time_minutes"],
    "Slower than estimated",
    "Within estimated time"
)


df["Month"] = df["trip_creation_time"].dt.strftime(
    "%b %Y"
)

df["Month Sort"] = (
    df["trip_creation_time"]
    .dt.to_period("M")
    .astype(str)
)


def extract_state(value):

    if pd.isna(value):
        return None

    match = re.search(
        r"\(([^()]*)\)\s*$",
        str(value)
    )

    if match:
        return match.group(1).strip()

    return None


df["Source State"] = df["source_name"].apply(
    extract_state
)

df["Destination State"] = df["destination_name"].apply(
    extract_state
)


# ==========================================
# 5. LOCATION AND ROUTE FUNCTIONS
# ==========================================

@st.cache_data(ttl=86400)
def get_coordinates(location):

    try:

        match = re.search(
            r"\(([^()]*)\)\s*$",
            str(location)
        )

        state = match.group(1).strip() if match else ""

        centre = re.sub(
            r"\([^()]*\)\s*$",
            "",
            str(location)
        ).strip()

        centre = re.sub(
            r"[_-]+",
            " ",
            centre
        )

        centre = re.sub(
            r"\b(WH|HUB|DC|FC|WAREHOUSE)\b",
            " ",
            centre,
            flags=re.IGNORECASE
        )

        centre = re.sub(
            r"\s+",
            " ",
            centre
        ).strip()

        geolocator = Nominatim(
            user_agent="india_smart_logistics_app_v2",
            timeout=15
        )

        queries = []

        if centre and state:
            queries.append(
                f"{centre}, {state}, India"
            )

        if centre:
            queries.append(
                f"{centre}, India"
            )

            first_word = centre.split()[0]

            if state:
                queries.append(
                    f"{first_word}, {state}, India"
                )

            queries.append(
                f"{first_word}, India"
            )

        for query in queries:

            result = geolocator.geocode(
                query,
                country_codes="in"
            )

            if result:

                lat = result.latitude
                lon = result.longitude

                if (
                    6 <= lat <= 37.5
                    and 68 <= lon <= 98.5
                ):

                    return [lat, lon]

    except Exception as e:

        print("Geocoding error:", e)

    return None


@st.cache_data(ttl=86400)
def get_driving_route(source_coords, destination_coords):

    try:

        url = (
            "https://router.project-osrm.org/route/v1/driving/"
            f"{source_coords[1]},{source_coords[0]};"
            f"{destination_coords[1]},{destination_coords[0]}"
            "?overview=full&geometries=geojson"
        )

        response = requests.get(
            url,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        if (
            data.get("code") == "Ok"
            and data.get("routes")
        ):

            route = data["routes"][0]

            return {

                "coordinates": route["geometry"]["coordinates"],

                "distance_km": (
                    route["distance"] / 1000
                ),

                "duration_hours": (
                    route["duration"] / 3600
                )

            }

    except Exception as e:

        print("Routing error:", e)

    return None


# ==========================================
# 6. INTRODUCTION
# ==========================================

st.markdown("""
<div class="hero">

<h1>🚚 India Smart Logistics</h1>

<p>
Delivery Time Prediction Using Machine Learning
</p>

<p>
An intelligent logistics analytics platform that estimates
transportation time using historical trip information,
route distance and logistics centre details.
</p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# 7. PROJECT IMPORTANCE
# ==========================================

st.markdown(
    '<div class="section-title">Why Shipment Time Prediction Matters</div>',
    unsafe_allow_html=True
)

st.write("""
Transportation is an important part of the supply chain.
Uncertain travel times can affect warehouse operations,
delivery planning and customer satisfaction.

This project uses Machine Learning to estimate how long
a logistics trip may take. The prediction can help logistics
teams plan transportation and identify trips that may take
longer than the estimated route time.
""")


col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="info-card">

    <h3>⏱️ Time Estimation</h3>

    <p>
    Estimate the expected travel duration
    before completing a logistics trip.
    </p>

    </div>
    """, unsafe_allow_html=True)


with col2:

    st.markdown("""
    <div class="info-card">

    <h3>📦 Better Planning</h3>

    <p>
    Support logistics teams in planning
    transportation and trip schedules.
    </p>

    </div>
    """, unsafe_allow_html=True)


with col3:

    st.markdown("""
    <div class="info-card">

    <h3>📊 Data Analysis</h3>

    <p>
    Understand historical trip performance
    through maps, charts and analytics.
    </p>

    </div>
    """, unsafe_allow_html=True)


st.markdown("### Project Objective")

st.write("""
The main objective is to develop a regression-based
Machine Learning system that predicts actual logistics
travel time in hours using route information and
historical transportation data.
""")


# ==========================================
# 8. DATASET OVERVIEW
# ==========================================

st.markdown(
    '<div class="section-title">Dataset Overview</div>',
    unsafe_allow_html=True
)

total_trips = len(df)

avg_time = df["actual_time_hours"].mean()

avg_distance = df["actual_distance"].mean()

total_sources = df["source_name"].nunique()


k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Total Trips",
    f"{total_trips:,}"
)

k2.metric(
    "Average Travel Time",
    f"{avg_time:.2f} hrs"
)

k3.metric(
    "Average Distance",
    f"{avg_distance:.2f} km"
)

k4.metric(
    "Source Centres",
    f"{total_sources:,}"
)


# ==========================================
# 9. DELIVERY TIME PREDICTION FORM
# ==========================================

st.markdown(
    '<div class="section-title">Delivery Time Prediction</div>',
    unsafe_allow_html=True
)

st.write("""
Select the source, destination, route type and expected
delivery date. Road distance and estimated route duration
will be calculated automatically.
""")


source_options = sorted(
    df["source_name"].dropna().unique().tolist()
)

destination_options = sorted(
    df["destination_name"].dropna().unique().tolist()
)

route_options = sorted(
    df["route_type"].dropna().unique().tolist()
)


if (
    not source_options
    or not destination_options
    or not route_options
):

    st.error(
        "The dataset does not contain enough location "
        "or route information."
    )

    st.stop()


# Default dates
today = date.today()

with st.form("prediction_form"):

    st.subheader("Trip Information")

    col1, col2 = st.columns(2)

    with col1:

        source = st.selectbox(
            "Source Logistics Centre",
            source_options
        )

        route_type = st.selectbox(
            "Route Type",
            route_options
        )

        trip_date = st.date_input(
            "Trip Date",
            value=today
        )

    with col2:

        destination = st.selectbox(
            "Destination Logistics Centre",
            destination_options
        )

        expected_delivery_date = st.date_input(
            "Expected Delivery Date",
            value=today + timedelta(days=1)
        )

    submitted = st.form_submit_button(
        "Predict Delivery Time",
        use_container_width=True
    )


# ==========================================
# 10. PREDICTION PROCESS
# ==========================================

if submitted:

    # Remove previous result before new prediction
    st.session_state.pop("last_trip", None)

    if expected_delivery_date < trip_date:

        st.error(
            "Expected delivery date cannot be before "
            "the trip date."
        )

    elif source == destination:

        st.error(
            "Please select different source and "
            "destination centres."
        )

    else:

        with st.spinner(
            "Finding logistics centres and calculating road route..."
        ):

            source_coords = get_coordinates(source)

            destination_coords = get_coordinates(
                destination
            )

            route_data = None

            if (
                source_coords
                and destination_coords
            ):

                route_data = get_driving_route(
                    source_coords,
                    destination_coords
                )


        if (
            not source_coords
            or not destination_coords
        ):

            st.error(
                "Could not locate one or both logistics centres. "
                "Please try different centres."
            )

        elif route_data is None:

            st.error(
                "Could not calculate the driving route. "
                "Please try again later."
            )

        else:

            # Automatic distance
            estimated_distance = route_data["distance_km"]

            # Automatic route duration
            estimated_time = route_data["duration_hours"]

            # Fixed internal start hour
            trip_hour = 10

            # Prepare model input
            input_data = pd.DataFrame([{

                "route_type": route_type,

                "source_name": source,

                "destination_name": destination,

                "estimated_distance": estimated_distance,

                "estimated_time_hours": estimated_time,

                "trip_hour": trip_hour,

                "trip_day": trip_date.day,

                "trip_month": trip_date.month,

                "trip_weekday": trip_date.weekday()

            }])


            # Machine Learning prediction
            predicted_hours = float(
                model.predict(input_data)[0]
            )

            predicted_hours = max(
                0,
                predicted_hours
            )

            predicted_minutes = (
                predicted_hours * 60
            )


            # Calculate arrival date and time
            expected_arrival = (

                pd.Timestamp(trip_date)

                + pd.Timedelta(hours=trip_hour)

                + pd.Timedelta(hours=predicted_hours)

            )


            # Compare predicted arrival with expected date
            is_late = (
                expected_arrival.date()
                > expected_delivery_date
            )


            # Store prediction for map section
            st.session_state["last_trip"] = {

                "source": source,

                "destination": destination,

                "route_type": route_type,

                "source_coords": source_coords,

                "destination_coords": destination_coords,

                "route_coordinates": route_data["coordinates"],

                "distance_km": estimated_distance,

                "route_hours": estimated_time,

                "predicted_hours": predicted_hours,

                "predicted_minutes": predicted_minutes,

                "expected_delivery_date": expected_delivery_date,

                "arrival_date": expected_arrival.date(),

                "arrival_time": expected_arrival.strftime(
                    "%I:%M %p"
                ),

                "is_late": is_late

            }


            # ==================================
            # DISPLAY PREDICTION RESULT
            # ==================================

            st.markdown("---")

            st.subheader("Prediction Result")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.markdown(f"""
                <div class="result-card">

                <p>Predicted Actual Travel Time</p>

                <h1>{predicted_hours:.2f} Hours</h1>

                <p>{predicted_minutes:.0f} minutes approximately</p>

                </div>
                """, unsafe_allow_html=True)


            with result_col2:

                st.markdown(f"""
                <div class="result-card">

                <p>Predicted Arrival</p>

                <h1>{expected_arrival.strftime("%d %b")}</h1>

                <p>{expected_arrival.strftime("%I:%M %p")}</p>

                </div>
                """, unsafe_allow_html=True)


            st.markdown("### Delivery Date Comparison")

            st.write(
                f"**Expected Delivery Date:** "
                f"{expected_delivery_date.strftime('%d %B %Y')}"
            )

            st.write(
                f"**Predicted Arrival Date:** "
                f"{expected_arrival.strftime('%d %B %Y')}"
            )


            if is_late:

                st.warning(
                    "Potential late delivery: predicted arrival "
                    "is after the expected delivery date."
                )

            else:

                st.success(
                    "Predicted arrival is on or before the "
                    "expected delivery date."
                )


            st.caption(
                "The model assumes a 10:00 AM trip start. "
                "The delivery comparison uses calendar dates, "
                "not a promised delivery time."
            )


# ==========================================
# 11. INDIA LOGISTICS NETWORK MAP
# ==========================================

st.markdown("---")

st.subheader("India Logistics Network Map")

st.write("""
Explore logistics activity across Indian states.
After prediction, the selected source and destination
will be connected through a driving route.
""")


geojson_path = "dataset/india_states.geojson"


try:

    # Load India GeoJSON
    with open(
        geojson_path,
        "r",
        encoding="utf-8"
    ) as file:

        india_geojson = json.load(file)


    # Extract historical state activity
    source_states = (
        df["Source State"]
        .dropna()
        .astype(str)
        .tolist()
    )

    destination_states = (
        df["Destination State"]
        .dropna()
        .astype(str)
        .tolist()
    )

    all_states = (
        source_states + destination_states
    )

    state_activity = (
        pd.Series(all_states)
        .value_counts()
        .to_dict()
    )


    # Add activity to GeoJSON features
    for feature in india_geojson["features"]:

        state_name = (
            feature["properties"].get("ST_NM")
        )

        feature["properties"]["activity"] = (
            state_activity.get(state_name, 0)
        )


    # Create India map
    india_map = folium.Map(
        location=[22.5, 82.0],
        zoom_start=5,
        tiles="CartoDB positron"
    )


    # Add state boundaries
    folium.GeoJson(

        india_geojson,

        name="Indian States",

        style_function=lambda feature: {

            "fillColor": (

                "#084594"
                if feature["properties"]["activity"] > 1000

                else "#2171b5"
                if feature["properties"]["activity"] > 500

                else "#6baed6"
                if feature["properties"]["activity"] > 100

                else "#c6dbef"
                if feature["properties"]["activity"] > 0

                else "#eeeeee"

            ),

            "color": "#333333",

            "weight": 1,

            "fillOpacity": 0.45

        },

        tooltip=folium.GeoJsonTooltip(

            fields=["ST_NM", "activity"],

            aliases=[
                "State:",
                "Centre records:"
            ]

        )

    ).add_to(india_map)


    # ==================================
    # ADD PREDICTED ROUTE
    # ==================================

    trip = st.session_state.get(
        "last_trip"
    )


    if trip:

        st.markdown("### Predicted Shipment Route")

        st.write(
            f"**{trip['source']}** → "
            f"**{trip['destination']}**"
        )


        # Source marker
        folium.Marker(

            location=trip["source_coords"],

            tooltip="Source: " + trip["source"],

            popup="Shipment Starting Point",

            icon=folium.Icon(
                color="green",
                icon="play"
            )

        ).add_to(india_map)


        # Destination marker
        folium.Marker(

            location=trip["destination_coords"],

            tooltip="Destination: " + trip["destination"],

            popup="Shipment Destination",

            icon=folium.Icon(
                color="red",
                icon="flag"
            )

        ).add_to(india_map)


        # Convert coordinates
        route_points = [

            [point[1], point[0]]

            for point in trip["route_coordinates"]

        ]


        # Draw route
        folium.PolyLine(

            route_points,

            color="#ff4b4b",

            weight=5,

            opacity=0.9,

            tooltip="Driving Route"

        ).add_to(india_map)


        # Zoom to selected route
        india_map.fit_bounds(
            route_points
        )


        st.success(
            "Source, destination and driving route displayed."
        )


    else:

        st.info(
            "Select your trip details and click "
            "'Predict Delivery Time' to display the route."
        )


    # Display map as HTML
    map_html = india_map.get_root().render()

    components.html(
        map_html,
        height=650,
        scrolling=False
    )


    # ==================================
    # AUTOMATIC ROUTE AND TIME ESTIMATION
    # ==================================

    if trip:

        st.markdown("### Automatic Route & Time Estimation")

        c1, c2, c3 = st.columns(3)


        c1.metric(

            "Predicted Travel Time",

            f"{trip['predicted_hours']:.2f} hrs"

        )


        c2.metric(

            "Estimated Route Hours",

            f"{trip['route_hours']:.2f} hrs"

        )


        difference = (

            trip["predicted_hours"]
            - trip["route_hours"]

        )


        c3.metric(

            "Time Difference",

            f"{difference:+.2f} hrs"

        )


        st.write(
            f"**Automatically Calculated Road Distance:** "
            f"{trip['distance_km']:.2f} km"
        )


        st.write(
            f"**Route Type:** {trip['route_type']}"
        )


        st.write(
            f"**Expected Delivery Date:** "
            f"{trip['expected_delivery_date'].strftime('%d %B %Y')}"
        )


        st.write(
            f"**Predicted Arrival:** "
            f"{trip['arrival_date'].strftime('%d %B %Y')} "
            f"at {trip['arrival_time']}"
        )


        if trip["is_late"]:

            st.warning(
                "Potential late delivery based on the "
                "expected delivery date."
            )

        else:

            st.success(
                "Predicted arrival is on or before "
                "the expected delivery date."
            )


    # Map legend
    st.markdown("### Map Legend")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown("🟦 **High**")
        st.caption("Above 1000")

    with col2:
        st.markdown("🔵 **Medium**")
        st.caption("501–1000")

    with col3:
        st.markdown("🔹 **Low**")
        st.caption("101–500")

    with col4:
        st.markdown("⬜ **Very low**")
        st.caption("1–100")

    with col5:
        st.markdown("⬜ **No records**")
        st.caption("0")


except FileNotFoundError:

    st.error(
        "India GeoJSON file not found. "
        "Place india_states.geojson inside the dataset folder."
    )


except Exception as e:

    st.error(
        f"Map loading error: {e}"
    )


# ==========================================
# 12. HISTORICAL TRIP PERFORMANCE
# ==========================================

st.markdown(
    '<div class="section-title">Historical Trip Performance</div>',
    unsafe_allow_html=True
)

st.write("""
This chart compares actual travel time with the dataset's
estimated route time. It does not represent an official
customer delivery status or contractual SLA.
""")


performance_counts = (
    df["Trip Performance"]
    .value_counts()
    .reset_index()
)

performance_counts.columns = [
    "Performance",
    "Trips"
]


fig_pie = px.pie(

    performance_counts,

    names="Performance",

    values="Trips",

    hole=0.5,

    title="Actual Time vs Estimated Route Time",

    color="Performance",

    color_discrete_map={

        "Within estimated time": "#16A085",

        "Slower than estimated": "#E67E22"

    }

)


fig_pie.update_traces(
    textposition="inside",
    textinfo="percent+label"
)


st.plotly_chart(
    fig_pie,
    use_container_width=True
)


# ==========================================
# 13. MONTHLY SHIPMENT TREND
# ==========================================

st.markdown(
    '<div class="section-title">Monthly Logistics Trend</div>',
    unsafe_allow_html=True
)


monthly_data = (

    df.groupby("Month Sort")

    .agg(

        Total_Trips=("trip_uuid", "count"),

        Average_Travel_Time=(
            "actual_time_hours",
            "mean"
        )

    )

    .reset_index()

)


monthly_data["Month"] = pd.to_datetime(
    monthly_data["Month Sort"]
).dt.strftime("%b %Y")


fig_monthly = go.Figure()


fig_monthly.add_trace(

    go.Bar(

        x=monthly_data["Month"],

        y=monthly_data["Total_Trips"],

        name="Total Trips",

        marker_color="#176B87"

    )

)


fig_monthly.update_layout(

    title="Monthly Trip Volume",

    xaxis_title="Month",

    yaxis_title="Number of Trips",

    template="plotly_white"

)


st.plotly_chart(
    fig_monthly,
    use_container_width=True
)


fig_time = px.line(

    monthly_data,

    x="Month",

    y="Average_Travel_Time",

    markers=True,

    title="Monthly Average Actual Travel Time",

    labels={

        "Month": "Month",

        "Average_Travel_Time": "Average Time (Hours)"

    }

)


fig_time.update_layout(
    template="plotly_white"
)


st.plotly_chart(
    fig_time,
    use_container_width=True
)


# ==========================================
# 14. ROUTE TYPE ANALYSIS
# ==========================================

st.markdown(
    '<div class="section-title">Route Type Analysis</div>',
    unsafe_allow_html=True
)


route_analysis = (

    df.groupby("route_type")

    .agg(

        Total_Trips=("trip_uuid", "count"),

        Average_Time=("actual_time_hours", "mean"),

        Average_Distance=("actual_distance", "mean")

    )

    .reset_index()

)


col1, col2 = st.columns(2)


with col1:

    fig_route = px.bar(

        route_analysis,

        x="route_type",

        y="Total_Trips",

        color="route_type",

        title="Trips by Route Type",

        labels={

            "route_type": "Route Type",

            "Total_Trips": "Number of Trips"

        }

    )


    st.plotly_chart(
        fig_route,
        use_container_width=True
    )


with col2:

    fig_route_time = px.bar(

        route_analysis,

        x="route_type",

        y="Average_Time",

        color="route_type",

        title="Average Travel Time by Route Type",

        labels={

            "route_type": "Route Type",

            "Average_Time": "Average Time (Hours)"

        }

    )


    st.plotly_chart(
        fig_route_time,
        use_container_width=True
    )


# ==========================================
# 15. MODEL PERFORMANCE
# ==========================================

st.markdown(
    '<div class="section-title">Machine Learning Model Performance</div>',
    unsafe_allow_html=True
)


st.write("""
The project compares three regression algorithms.
The Random Forest model was selected based on the
lowest Mean Absolute Error on the supplied test split.
""")


try:

    results = pd.read_csv(
        "models/model_comparison.csv"
    )


    st.dataframe(

        results.round(3),

        use_container_width=True,

        hide_index=True

    )


    fig_model = px.bar(

        results,

        x="Model",

        y="MAE",

        color="Model",

        title="Model Comparison - Mean Absolute Error",

        labels={

            "MAE": "Mean Absolute Error (Hours)"

        }

    )


    st.plotly_chart(
        fig_model,
        use_container_width=True
    )


    selected = results[
        results["Model"] == model_name
    ]


    if not selected.empty:

        selected = selected.iloc[0]

        c1, c2, c3 = st.columns(3)


        c1.metric(
            "Best Model",
            model_name
        )


        c2.metric(
            "MAE",
            f"{selected['MAE']:.3f} hrs"
        )


        c3.metric(
            "R² Score",
            f"{selected['R2 Score']:.3f}"
        )


except FileNotFoundError:

    st.warning(
        "Model comparison file not found."
    )


# ==========================================
# 16. FOOTER
# ==========================================

st.markdown("---")


st.markdown("""
<center>

<h3>India Smart Logistics 🚚</h3>

<p>
Machine Learning Based Delivery Time Prediction
</p>

<p>
Developed using Python, Pandas, Scikit-learn and Streamlit
</p>

<p>
Historical dataset: Delhivery Logistics
</p>

</center>
""", unsafe_allow_html=True)
