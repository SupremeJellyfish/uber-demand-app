"""
Flask application for predicting Uber trip demand using a trained machine‑learning model.

This app loads a pre‑trained RandomForestRegressor model that was trained on
Uber TLC FOIL aggregated daily data from January and February 2015.  The model
expects the following features for a given date:

    * active_vehicles – the estimated number of active Uber vehicles on the day
    * dayofweek      – integer (0=Monday, 6=Sunday) derived from the date
    * day            – day of the month (1–31)
    * month          – calendar month (1–12)
    * weekofyear     – ISO week number of the year

The form on the web page allows the user to specify a date and an optional
estimate for the number of active vehicles.  If the active vehicle count is
left blank the app substitutes the mean value from the training data
(~1307 vehicles).  The predicted number of trips is displayed on the same
page.

To run locally:

    pip install -r requirements.txt
    export FLASK_APP=app.py
    flask run

For production on platforms such as Render or Railway use the provided
Procfile and runtime.txt.
"""

from datetime import datetime
from flask import Flask, render_template, request
import joblib
import os

# Create the Flask application
app = Flask(__name__)

# Path to the trained model (relative to this file)
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'uber_model.pkl')

# Load the trained model at startup
model = joblib.load(MODEL_PATH)

# Mean active vehicles from the training dataset (used as default when no value is provided).
DEFAULT_ACTIVE_VEHICLES = 1307.4350282485875


def prepare_features(date_str: str, active_vehicles_input: str):
    """Create a feature vector for the given date and active vehicle input.

    Args:
        date_str (str): Date in ISO format (YYYY‑MM‑DD).
        active_vehicles_input (str): User supplied active vehicle count or empty string.

    Returns:
        list[float]: A list of feature values in the order expected by the model.
    """
    # Parse the date string into a datetime object
    try:
        date = datetime.strptime(date_str, '%Y-%m-%d')
    except ValueError:
        raise ValueError('Invalid date format. Please use YYYY‑MM‑DD.')

    # Determine the active vehicle value
    if active_vehicles_input:
        try:
            active_vehicles = float(active_vehicles_input)
        except ValueError:
            raise ValueError('Active vehicles must be a number.')
    else:
        active_vehicles = DEFAULT_ACTIVE_VEHICLES

    # Derive date features
    dayofweek = date.weekday()          # Monday=0, Sunday=6
    day = date.day
    month = date.month
    # ISO week number as integer
    weekofyear = int(date.isocalendar().week)

    # Return features in the expected order
    return [active_vehicles, dayofweek, day, month, weekofyear]


@app.route('/', methods=['GET', 'POST'])
def index():
    """Handle the home page with form submission and prediction display."""
    prediction = None
    error_message = None
    # Default values for the form
    date_value = ''
    active_vehicles_value = ''

    if request.method == 'POST':
        date_value = request.form.get('date', '')
        active_vehicles_value = request.form.get('active_vehicles', '')
        try:
            features = prepare_features(date_value, active_vehicles_value)
            # Model expects a 2D array-like structure
            predicted_trips = model.predict([features])[0]
            # Round to nearest whole trip for display purposes
            prediction = int(round(predicted_trips))
        except Exception as e:
            error_message = str(e)

    return render_template('index.html', prediction=prediction,
                           error_message=error_message,
                           date_value=date_value,
                           active_vehicles_value=active_vehicles_value)


if __name__ == '__main__':
    # When run directly, start the development server
    app.run(host='0.0.0.0', port=5000, debug=True)