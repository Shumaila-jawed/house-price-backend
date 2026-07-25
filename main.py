from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

# ===========================
# Load model + feature names once, on startup
# ===========================
model = joblib.load("house_price_model.pkl")
feature_names = joblib.load("feature_names.pkl")

app = FastAPI(title="House Price Predictor API")

# ===========================
# Allow the Next.js frontend to call this API
# (once deployed, replace "*" with your actual Vercel URL for safety)
# ===========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class HouseInput(BaseModel):
    bedrooms: int
    bathrooms: int
    square_feet: int
    lot_size_sqft: int
    year_built: int
    garage_spaces: int
    distance_to_city_center_km: float
    crime_rate_index: float
    nearby_school_rating: float
    parking_spaces: int
    days_on_market: int
    city: str
    property_type: str
    furnished: str
    property_condition: str
    swimming_pool: str


@app.get("/")
def root():
    return {"status": "ok", "message": "House Price Predictor API is running"}


@app.post("/predict")
def predict(data: HouseInput):
    try:
        input_df = pd.DataFrame([data.model_dump()])

        # One-hot encode the same way training data was encoded
        input_df = pd.get_dummies(input_df)

        # Align columns with what the model was trained on
        input_df = input_df.reindex(columns=feature_names, fill_value=0)

        prediction = model.predict(input_df)[0]

        return {"predicted_price": round(float(prediction), 2)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
