import math
import logging
from typing import List, Optional
import numpy as np

from fastapi import FastAPI, HTTPException, Status, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

# -------------------------------------------------------------------
# Security & Logging Setup
# -------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("MARISAFE_SECURE_ENGINE")

app = FastAPI(
    title="MARISAFE AI - Secure Fusion Engine",
    description="Production-hardened maritime radar-hydrophone sensor fusion system.",
    version="1.0.1",
    docs_url="/docs",      # Restrict/disable in production environments
    redoc_url=None        # Disable ReDoc to minimize attack surface
)

# CORS Hardening: Explicitly restrict origins in production
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type", "Authorization"],
)

# Security Headers Middleware
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


# -------------------------------------------------------------------
# Input Validation Models (Strict Schema Bounds & Sanitization)
# -------------------------------------------------------------------

class EnvironmentalContext(BaseModel):
    visibility_km: float = Field(..., ge=0.0, le=100.0, description="Visibility in km")
    sea_state: int = Field(..., ge=0, le=12, description="Beaufort scale sea state (0-12)")
    rain_rate_mm_hr: float = Field(..., ge=0.0, le=300.0, description="Precipitation rate in mm/hr")

class RadarObservation(BaseModel):
    target_id: str = Field(..., min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_\-]+$")
    range_m: float = Field(..., ge=0.0, le=100000.0, description="Target range in meters")
    bearing_deg: float = Field(..., ge=0.0, lt=360.0, description="Target bearing in degrees [0, 360)")
    signal_strength: float = Field(..., ge=0.0, le=1.0, description="Signal strength [0.0, 1.0]")
    estimated_speed_knots: float = Field(..., ge=0.0, le=100.0, description="Target speed in knots")
    estimated_heading_deg: float = Field(..., ge=0.0, lt=360.0, description="Target heading [0, 360)")

class AcousticObservation(BaseModel):
    bearing_deg: float = Field(..., ge=0.0, lt=360.0, description="Acoustic bearing [0, 360)")
    spectral_energy: float = Field(..., ge=0.0, le=1.0, description="Energy intensity [0.0, 1.0]")
    is_vessel_signature: bool
    confidence: float = Field(..., ge=0.0, le=1.0, description="Acoustic confidence [0.0, 1.0]")

class OwnShipState(BaseModel):
    speed_knots: float = Field(..., ge=0.0, le=70.0, description="Own ship speed in knots")
    heading_deg: float = Field(..., ge=0.0, lt=360.0, description="Own ship heading [0, 360)")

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


# -------------------------------------------------------------------
# Secure Mathematical Engine
# -------------------------------------------------------------------

class SecureMaritimeFusionEngine:
    """
    Robust fusion engine with bounds-checked mathematical operations 
    and division-by-zero protection.
    """

    @staticmethod
    def calculate_environmental_weights(env: EnvironmentalContext) -> tuple[float, float]:
        radar_degradation = min(1.0, (env.rain_rate_mm_hr / 20.0) + (env.sea_state / 10.0))
        radar_weight = max(0.2, 0.8 - (0.5 * radar_degradation))
        acoustic_weight = max(0.0, 1.0 - radar_weight)
        return radar_weight, acoustic_weight

    @classmethod
    def fuse_target_confidence(
        cls, 
        radar: RadarObservation, 
        acoustic: Optional[AcousticObservation], 
        env: EnvironmentalContext
    ) -> tuple[float, List[str]]:
        
        evidence: List[str] = []
        radar_w, acoustic_w = cls.calculate_environmental_weights(env)
        
        radar_conf = radar.signal_strength
        evidence.append(f"Validated radar signal strength: {radar_conf:.2f} (Weight: {radar_w:.2f})")
        
        fused_conf = radar_conf * radar_w
        
        if acoustic is not None:
            # Normalized angular distance handling wrap-around safely
            bearing_diff = abs((radar.bearing_deg - acoustic.bearing_deg + 180.0) % 360.0 - 180.0)
            
            if bearing_diff < 15.0 and acoustic.is_vessel_signature:
                acoustic_contribution = acoustic.confidence * acoustic_w
                fused_conf += acoustic_contribution + 0.15
                evidence.append(f"Acoustic feedback verified vessel signature at {acoustic.bearing_deg:.1f}°.")
            else:
                evidence.append(f"Acoustic signal bearing mismatch (delta: {bearing_diff:.1f}°).")
        else:
            if env.visibility_km < 1.0:
                evidence.append("Low visibility environment; unverified by secondary acoustic source.")
        
        # Guard against array/float overflow
        final_confidence = float(np.clip(fused_conf, 0.0, 1.0))
        return final_confidence, evidence

    @staticmethod
    def calculate_kinematics(radar: RadarObservation, own_ship: OwnShipState) -> tuple[float, float]:
        """
        Defensive TCPA/DCPA computation with epsilon protection against float zero-division.
        """
        KNOTS_TO_MS = 0.514444
        v_own = own_ship.speed_knots * KNOTS_TO_MS
        v_target = radar.estimated_speed_knots * KNOTS_TO_MS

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

        # Safe division check using epsilon thresholds
        EPSILON = 1e-7
        if v_rel_sq < EPSILON:
            return 9999.0, radar.range_m

        tcpa = -(rx * vx_rel + ry * vy_rel) / v_rel_sq
        tcpa = max(0.0, tcpa)

        dcpa_x = rx + vx_rel * tcpa
        dcpa_y = ry + vy_rel * tcpa
        dcpa = math.sqrt(dcpa_x**2 + dcpa_y**2)

        return tcpa, dcpa

    @classmethod
    def calculate_threat_score(cls, confidence: float, dcpa: float, tcpa: float) -> float:
        dcpa_factor = max(0.0, 1.0 - (dcpa / 1000.0))
        tcpa_factor = max(0.0, 1.0 - (tcpa / 600.0))
        
        raw_threat = (0.5 * dcpa_factor + 0.5 * tcpa_factor) * 100.0
        threat_score = raw_threat * confidence
        return float(np.clip(threat_score, 0.0, 100.0))

    @classmethod
    def recommend_safe_corridor(cls, radar: RadarObservation, own_ship: OwnShipState, threat_score: float) -> float:
        if threat_score < 40.0:
            return own_ship.heading_deg

        best_heading = own_ship.heading_deg
        min_risk = float('inf')

        for angle_offset in np.linspace(-45.0, 45.0, 19):
            candidate_heading = (own_ship.heading_deg + angle_offset) % 360.0
            candidate_own = OwnShipState(speed_knots=own_ship.speed_knots, heading_deg=candidate_heading)
            
            c_tcpa, c_dcpa = cls.calculate_kinematics(radar, candidate_own)
            risk_penalty = (1000.0 / (c_dcpa + 1.0)) + (abs(angle_offset) * 0.5)
            
            if risk_penalty < min_risk:
                min_risk = risk_penalty
                best_heading = candidate_heading

        return float(best_heading)


# -------------------------------------------------------------------
# Secure REST API Endpoints
# -------------------------------------------------------------------

@app.post(
    "/api/v1/fuse-target", 
    response_model=FusedTargetResponse,
    status_code=Status.HTTP_200_OK
)
def fuse_sensor_data(data: TargetFusionRequest):
    try:
        fused_conf, evidence = SecureMaritimeFusionEngine.fuse_target_confidence(
            data.radar_obs, data.acoustic_obs, data.environment
        )

        tcpa, dcpa = SecureMaritimeFusionEngine.calculate_kinematics(data.radar_obs, data.own_ship)
        threat_score = SecureMaritimeFusionEngine.calculate_threat_score(fused_conf, dcpa, tcpa)
        
        if threat_score > 60.0:
            evidence.append(f"CRITICAL WARNING: DCPA predicted at {dcpa:.1f}m within {tcpa:.0f}s.")

        safe_heading = SecureMaritimeFusionEngine.recommend_safe_corridor(
            data.radar_obs, data.own_ship, threat_score
        )

        return FusedTargetResponse(
            target_id=data.radar_obs.target_id,
            fused_confidence=round(fused_conf, 3),
            distance_m=round(data.radar_obs.range_m, 1),
            bearing_deg=round(data.radar_obs.bearing_deg, 1),
            time_to_closest_point_sec=round(tcpa, 1),
            distance_at_closest_point_m=round(dcpa, 1),
            threat_score=round(threat_score, 1),
            recommended_heading_deg=round(safe_heading, 1),
            explanation_evidence=evidence
        )
        
    except Exception as err:
        logger.error(f"Internal processing error: {str(err)}", exc_info=False)
        raise HTTPException(
            status_code=Status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing sensor telemetry safely."
        )

if __name__ == "__main__":
    import uvicorn
    # Server configuration hardened: turn off hot-reloading in production
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False, server_header=False)