# ✈️ AI Trip Planner & Pilot Assistant

A Streamlit-based flight assistant application with AI-powered trip planning, pilot emergency route planning, and airport dataset exploration.

## Features

### 🛫 Customer Trip Planner
- Search real-time flights using **Amadeus API**
- AI-powered travel recommendations via **Cerebras API**
- Smart city-to-IATA code conversion with typo suggestions
- Priority-based flight sorting (Savings, Time, Leisure, Business)
- Deep links to Skyscanner for booking

### 🚨 Pilot Emergency Mode
- Emergency landing option finder based on aircraft range
- Nearby airport search using Haversine distance calculation
- Risky terrain identification via **OpenStreetMap API**
- AI-powered ATC recommendations
- Interactive map visualization with Folium

### 📊 Dataset Explorer
- 3D elevation map of airports worldwide
- Country distribution charts
- Airport type pie charts
- City search with fuzzy matching
- Custom pivot tables

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/nguyenduckanh123-bot/AI-Trip-Planner-and-Pilot-Assistant.git
   cd AI-Trip-Planner-and-Pilot-Assistant
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   
   Create a `.env` file in the project root:
   ```
   CEREBRAS_API_KEY=your_cerebras_api_key
   AMADEUS_API_KEY=your_amadeus_api_key
   AMADEUS_API_SECRET=your_amadeus_api_secret
   ```

4. **Run the application**
   ```bash
   streamlit run BrunoCS230FinalProject.py
   ```

## API Keys Required

| Service | Purpose | Get it at |
|---------|---------|-----------|
| Cerebras | AI recommendations | [cloud.cerebras.ai](https://cloud.cerebras.ai) |
| Amadeus | Flight search | [developers.amadeus.com](https://developers.amadeus.com) |

## Dataset
Uses `airport-codes.csv` containing worldwide airport data including coordinates, IATA codes, and elevation.

## Tech Stack
- **Frontend**: Streamlit
- **AI**: Cerebras (LLaMA models)
- **APIs**: Amadeus, OpenStreetMap Overpass
- **Visualization**: Folium, PyDeck, Matplotlib
- **Data**: Pandas, NumPy

## Author
Nguyen Duc Anh - CS230 Section 4

## License
This project is for educational purposes.
