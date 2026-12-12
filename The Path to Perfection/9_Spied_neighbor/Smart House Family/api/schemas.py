"""Pydantic-модели для запросов и ответов API."""
from pydantic import BaseModel, Field
from typing import Optional


class DesignRequest(BaseModel):
    floors: int = Field(2, ge=1, le=10)
    area_m2: int = Field(120, ge=20, le=1000)


class ConcreteRequest(BaseModel):
    volume_m3: float = Field(..., gt=0, le=10000)
    grade: str = Field("M300", pattern="^M(100|200|300|400)$")
    ambient_temp_c: float = Field(15, ge=-30, le=50)
    mixer_method: str = Field("бетономешалка")
    compaction_method: str = Field("вибратор")


class HouseRequest(BaseModel):
    floors: int = Field(2, ge=1, le=10)
    area_m2: int = Field(120, ge=20, le=1000)
    grade: str = Field("M300", pattern="^M(100|200|300|400)$")
    ambient_temp_c: float = Field(15, ge=-30, le=50)
    visualize: bool = Field(False, description="Сгенерировать Plotly HTML")


class HealthResponse(BaseModel):
    status: str
    version: str
    family: list[str]
