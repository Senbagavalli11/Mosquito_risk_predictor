# utils/weather.py
import requests
from datetime import datetime, timezone
from dateutil import parser as date_parser  # pip install python-dateutil

def _safe_get(arr, idx, default=None):
    try:
        return arr[idx]
    except Exception:
        return default

def _as_number(x):
    try:
        return float(x)
    except Exception:
        return None

def _find_nearest_index(time_list, target_iso):
    """
    time_list: list of ISO strings
    target_iso: ISO string
    returns index of nearest time
    """
    try:
        target = date_parser.isoparse(target_iso)
        times = [date_parser.isoparse(t) for t in time_list]
        diffs = [abs((t - target).total_seconds()) for t in times]
        return int(diffs.index(min(diffs)))
    except Exception:
        # fallback: try exact match
        try:
            return time_list.index(target_iso)
        except Exception:
            return None

def get_weather_data(lat, lon, debug=False):
    """
    Returns a normalized dict:
    {
      'tempmax': float or None,
      'tempmin': float or None,
      'temp': float or None,
      'humidity': float or None,
      'precipitation': float or None,
      'windspeed': float or None,
      'cloudcover': float or None
    }

    Uses Open-Meteo (no API key).
    """
    try:
        base = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "relativehumidity_2m,cloudcover,precipitation",
            "daily": "temperature_2m_max,temperature_2m_min",
            "current_weather": "true",
            "timezone": "auto"
        }
        r = requests.get(base, params=params, timeout=12)
        r.raise_for_status()
        data = r.json()
        if debug:
            print("OPEN-METEO RAW:", data)

        # current weather block (temperature, windspeed, time)
        current = data.get("current_weather", {}) or {}
        temp_now = _as_number(current.get("temperature"))
        wind_now = _as_number(current.get("windspeed"))
        current_time = current.get("time")

        # daily max/min (today is index 0)
        daily = data.get("daily", {}) or {}
        tempmax = _as_number(_safe_get(daily.get("temperature_2m_max", []), 0))
        tempmin = _as_number(_safe_get(daily.get("temperature_2m_min", []), 0))

        # hourly arrays for humidity, precip, cloudcover
        hourly = data.get("hourly", {}) or {}
        times = hourly.get("time", [])

        idx = None
        if current_time and times:
            idx = _find_nearest_index(times, current_time)

        humidity = None
        precipitation = None
        cloudcover = None
        if idx is not None:
            humidity = _as_number(_safe_get(hourly.get("relativehumidity_2m", []), idx))
            precipitation = _as_number(_safe_get(hourly.get("precipitation", []), idx))
            cloudcover = _as_number(_safe_get(hourly.get("cloudcover", []), idx))

        # fallback: if tempmax/min missing, derive from temp_now +/- small margin
        if tempmax is None and temp_now is not None:
            tempmax = temp_now + 0.5
        if tempmin is None and temp_now is not None:
            tempmin = temp_now - 0.5

        return {
            "tempmax": round(tempmax, 2) if tempmax is not None else None,
            "tempmin": round(tempmin, 2) if tempmin is not None else None,
            "temp": round(temp_now, 2) if temp_now is not None else None,
            "humidity": round(humidity, 1) if humidity is not None else None,
            "precipitation": round(precipitation, 2) if precipitation is not None else 0.0,
            "windspeed": round(wind_now, 2) if wind_now is not None else None,
            "cloudcover": round(cloudcover, 1) if cloudcover is not None else None
        }

    except Exception as e:
        if debug:
            import traceback
            traceback.print_exc()
        # return None values so app can show friendly message instead of wrong numbers
        return {
            "tempmax": None,
            "tempmin": None,
            "temp": None,
            "humidity": None,
            "precipitation": None,
            "windspeed": None,
            "cloudcover": None
        }