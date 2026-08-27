from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import math
from typing import List, Optional

app = FastAPI(
    title="MARISAFE AI - Core Fusion Engine",
    description="Adaptive Maritime Radar-Hydrophone Sensor Fusion Engine",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class EnvironmentalContext(BaseModel):
    visibility_km: float
    sea_state: int
    rain_rate_mm_hr: float

class RadarObservation(BaseModel):
    target_id: str
    range_m: float
    bearing_deg: float
    signal_strength: float
    estimated_speed_knots: float
    estimated_heading_deg: float

class AcousticObservation(BaseModel):
    bearing_deg: float
    spectral_energy: float
    is_vessel_signature: bool
    confidence: float

class OwnShipState(BaseModel):
    speed_knots: float
    heading_deg: float

class TargetFusionRequest(BaseModel):
    radar_obs: RadarObservation
    acoustic_obs: Optional[AcousticObservation] = None
    environment: EnvironmentalContext
    own_ship: OwnShipState

class FusedTargetResponse(BaseModel):
    target_id: str
    fused_confidence: float
    distance_m: float
    bearing_deg: float
    time_to_closest_point_sec: float
    distance_at_closest_point_m: float
    threat_score: float
    recommended_heading_deg: float
    explanation_evidence: List[str]

class MaritimeFusionEngine:
    @staticmethod
    def calculate_environmental_weights(env: EnvironmentalContext):
        radar_degradation = min(1.0, (env.rain_rate_mm_hr / 20.0) + (env.sea_state / 10.0))
        radar_weight = max(0.2, 0.8 - (0.5 * radar_degradation))
        acoustic_weight = 1.0 - radar_weight
        return radar_weight, acoustic_weight

    @classmethod
    def fuse_target_confidence(cls, radar: RadarObservation, acoustic: Optional[AcousticObservation], env: EnvironmentalContext):
        evidence = []
        radar_w, acoustic_w = cls.calculate_environmental_weights(env)
        radar_conf = radar.signal_strength
        evidence.append(f"Radar signal strength: {radar_conf:.2f} (Weight: {radar_w:.2f})")
        
        fused_conf = radar_conf * radar_w
        if acoustic is not None:
            bearing_diff = abs((radar.bearing_deg - acoustic.bearing_deg + 180) % 360 - 180)
            if bearing_diff < 15.0 and acoustic.is_vessel_signature:
                acoustic_contribution = acoustic.confidence * acoustic_w
                fused_conf += acoustic_contribution + 0.15
                evidence.append(f"Acoustic feedback confirmed target at bearing {acoustic.bearing_deg}°.")
            else:
                evidence.append(f"Acoustic signal unaligned with radar (delta: {bearing_diff:.1f}°).")
        else:
            if env.visibility_km < 1.0:
                evidence.append("Low visibility; lacking secondary acoustic confirmation.")
        
        return float(np.clip(fused_conf, 0.0, 1.0)), evidence

    @staticmethod
    def calculate_kinematics(radar: RadarObservation, own_ship: OwnShipState):
        v_own = own_ship.speed_knots * 0.514444
        v_target = radar.estimated_speed_knots * 0.514444

        rad_bearing = math.radians(radar.bearing_deg)
        rx = radar.range_m * math.sin(rad_bearing)
        ry = radar.range_m * math.cos(rad_bearing)

        own_rad = math.radians(own_ship.heading_deg)
        vx_own = v_own * math.sin(own_rad)
        vy_own = v_own * math.cos(own_rad)

        target_rad = math.radians(radar.estimated_heading_deg)
        vx_target = v_target * math.sin(target_rad)
        vy_target = v_target * math.cos(target_rad)

        vx_rel = vx_target - vx_own
        vy_rel = vy_target - vy_own
        v_rel_sq = vx_rel**2 + vy_rel**2

        if v_rel_sq < 1e-6:
            return 9999.0, radar.range_m

        tcpa = max(0.0, -(rx * vx_rel + ry * vy_rel) / v_rel_sq)
        dcpa_x = rx + vx_rel * tcpa
        dcpa_y = ry + vy_rel * tcpa
        return tcpa, math.sqrt(dcpa_x**2 + dcpa_y**2)

    @classmethod
    def calculate_threat_score(cls, confidence: float, dcpa: float, tcpa: float) -> float:
        dcpa_factor = max(0.0, 1.0 - (dcpa / 1000.0))
        tcpa_factor = max(0.0, 1.0 - (tcpa / 600.0))
        raw_threat = (0.5 * dcpa_factor + 0.5 * tcpa_factor) * 100.0
        return float(np.clip(raw_threat * confidence, 0.0, 100.0))

    @classmethod
    def recommend_safe_corridor(cls, radar: RadarObservation, own_ship: OwnShipState, threat_score: float) -> float:
        if threat_score < 40.0:
            return own_ship.heading_deg

        best_heading = own_ship.heading_deg
        min_risk = float('inf')

        for angle_offset in np.linspace(-45, 45, 19):
            candidate_heading = (own_ship.heading_deg + angle_offset) % 360
            candidate_own = OwnShipState(speed_knots=own_ship.speed_knots, heading_deg=candidate_heading)
            c_tcpa, c_dcpa = cls.calculate_kinematics(radar, candidate_own)
            risk_penalty = (1000.0 / (c_dcpa + 1.0)) + (abs(angle_offset) * 0.5)
            if risk_penalty < min_risk:
                min_risk = risk_penalty
                best_heading = candidate_heading

        return float(best_heading)

@app.post("/api/v1/fuse-target", response_model=FusedTargetResponse)
def fuse_sensor_data(data: TargetFusionRequest):
    fused_conf, evidence = MaritimeFusionEngine.fuse_target_confidence(
        data.radar_obs, data.acoustic_obs, data.environment
    )
    tcpa, dcpa = MaritimeFusionEngine.calculate_kinematics(data.radar_obs, data.own_ship)
    threat_score = MaritimeFusionEngine.calculate_threat_score(fused_conf, dcpa, tcpa)
    
    if threat_score > 60.0:
        evidence.append(f"HIGH RISK: DCPA {dcpa:.1f}m in {tcpa:.0f}s.")

    safe_heading = MaritimeFusionEngine.recommend_safe_corridor(data.radar_obs, data.own_ship, threat_score)

    return FusedTargetResponse(
        target_id=data.radar_obs.target_id,
        fused_confidence=round(fused_conf, 3),
        distance_m=data.radar_obs.range_m,
        bearing_deg=data.radar_obs.bearing_deg,
        time_to_closest_point_sec=round(tcpa, 1),
        distance_at_closest_point_m=round(dcpa, 1),
        threat_score=round(threat_score, 1),
        recommended_heading_deg=round(safe_heading, 1),
        explanation_evidence=evidence
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)