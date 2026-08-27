import httpx
import json

URL = "http://localhost:8000/api/v1/fuse-target"

scenarios = [
    {
        "name": "Scenario 1: Clear Weather (Radar Dominant)",
        "payload": {
            "radar_obs": {"target_id": "TGT-001", "range_m": 1200.0, "bearing_deg": 45.0, "signal_strength": 0.9, "estimated_speed_knots": 15.0, "estimated_heading_deg": 225.0},
            "acoustic_obs": None,
            "environment": {"visibility_km": 10.0, "sea_state": 1, "rain_rate_mm_hr": 0.0},
            "own_ship": {"speed_knots": 12.0, "heading_deg": 0.0}
        }
    },
    {
        "name": "Scenario 2: Heavy Fog & Rain (Cross-Modal Fusion)",
        "payload": {
            "radar_obs": {"target_id": "TGT-002", "range_m": 500.0, "bearing_deg": 10.0, "signal_strength": 0.35, "estimated_speed_knots": 14.0, "estimated_heading_deg": 180.0},
            "acoustic_obs": {"bearing_deg": 11.0, "spectral_energy": 0.85, "is_vessel_signature": True, "confidence": 0.9},
            "environment": {"visibility_km": 0.3, "sea_state": 5, "rain_rate_mm_hr": 25.0},
            "own_ship": {"speed_knots": 10.0, "heading_deg": 0.0}
        }
    }
]

def run_tests():
    with httpx.Client() as client:
        for sc in scenarios:
            print(f"\n--- Running {sc['name']} ---")
            response = client.post(URL, json=sc['payload'])
            if response.status_code == 200:
                print(json.dumps(response.json(), indent=2))
            else:
                print(f"Failed with status code: {response.status_code}")

if __name__ == "__main__":
    run_tests()