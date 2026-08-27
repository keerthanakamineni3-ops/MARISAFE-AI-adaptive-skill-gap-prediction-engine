import React, { useState } from 'react';
import './App.css';

function App() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const runSimulation = async () => {
    setLoading(true);
    const payload = {
      radar_obs: {
        target_id: "TGT-104",
        range_m: 650.0,
        bearing_deg: 15.0,
        signal_strength: 0.45,
        estimated_speed_knots: 12.0,
        estimated_heading_deg: 195.0
      },
      acoustic_obs: {
        bearing_deg: 14.2,
        spectral_energy: 0.82,
        is_vessel_signature: true,
        confidence: 0.88
      },
      environment: {
        visibility_km: 0.4,
        sea_state: 6,
        rain_rate_mm_hr: 18.0
      },
      own_ship: {
        speed_knots: 10.0,
        heading_deg: 0.0
      }
    };

    try {
      const response = await fetch('http://localhost:8000/api/v1/fuse-target', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await response.json();
      setResult(data);
    } catch (error) {
      console.error("Error communicating with backend:", error);
    }
    setLoading(false);
  };

  return (
    <div className="container">
      <header className="header">
        <h1>MARISAFE AI Dashboard</h1>
        <p>Adaptive Maritime Threat Intelligence & Collision Avoidance</p>
      </header>

      <main className="content">
        <button className="btn" onClick={runSimulation} disabled={loading}>
          {loading ? "Processing Sensor Fusion..." : "Simulate Heavy Fog Encounter"}
        </button>

        {result && (
          <div className="results-grid">
            <div className="card">
              <h3>Target Confidence</h3>
              <p className="metric">{(result.fused_confidence * 100).toFixed(1)}%</p>
              <p>Target ID: {result.target_id}</p>
            </div>

            <div className="card">
              <h3>Threat Score</h3>
              <p className={`metric ${result.threat_score > 50 ? 'danger' : 'safe'}`}>
                {result.threat_score} / 100
              </p>
              <p>TCPA: {result.time_to_closest_point_sec}s | DCPA: {result.distance_at_closest_point_m}m</p>
            </div>

            <div className="card">
              <h3>Recommended Heading</h3>
              <p className="metric">{result.recommended_heading_deg}°</p>
              <p>Evasive Safe Corridor</p>
            </div>

            <div className="card full-width">
              <h3>AI Decision Evidence & Explanation</h3>
              <ul>
                {result.explanation_evidence.map((item, index) => (
                  <li key={index}>{item}</li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;