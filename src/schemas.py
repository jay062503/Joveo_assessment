"""
Pydantic output schemas.
The brief is produced via structured LLM output bound to these models,
never parsed from free text.
"""

from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field


class Insight(BaseModel):
    finding: str = Field(description="One clear, specific finding")
    confidence: Literal["High", "Medium", "Low"] = Field(
        description=(
            "High = strong consistent evidence across many postings; "
            "Medium = partial or mixed evidence; "
            "Low = thin evidence, directional only"
        )
    )
    postings_behind: int = Field(description="Number of postings that support this finding")


class Recommendations(BaseModel):
    suggested_title: str = Field(description="Best job title to use in the posting")
    salary_band: str = Field(description="Suggested salary band, e.g. '$90k–$115k/yr'")
    top_skills: list[str] = Field(description="Top 5 skills to lead the job description with")


class DemandVolume(BaseModel):
    total_postings: int
    postings_last_30_days: int
    top_hiring_employers: list[str] = Field(description="Up to 5 employers with the most openings")


class Compensation(BaseModel):
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_median: Optional[float] = None
    salary_p25: Optional[float] = None
    salary_p75: Optional[float] = None
    currency: str = "USD"
    period: Literal["annual", "hourly", "monthly"] = "annual"
    disclosure_rate: float = Field(
        description="Share of postings that include salary info, 0–1"
    )
    note: Optional[str] = Field(
        default=None,
        description="Caveat when data is sparse or inconsistent"
    )


class SkillCount(BaseModel):
    skill: str
    count: int


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    demand: DemandVolume
    compensation: Compensation
    top_skills: list[SkillCount] = Field(description="Most-requested skills, deduplicated")
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_reason: str = Field(description="One-line reason for the outlook")
    run_notes: str = Field(
        description=(
            "Questions asked and answers given, postings analysed, "
            "any assumptions made, and any data gaps"
        )
    )
