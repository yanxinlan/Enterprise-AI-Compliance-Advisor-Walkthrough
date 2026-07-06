from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field

class RiskIndicators(BaseModel):
    severity: str
    fine_tier: Optional[str] = None
    fine_exposure: Optional[str] = None
    fine_basis: Optional[str] = None

class Finding(BaseModel):
    article_id: str
    article_title: str
    source_regulation: str
    article_content: str
    cross_references: List[Any] = Field(default_factory=list)
    embedded_cross_reference_content: Dict[str, str] = Field(default_factory=dict)
    risk_indicators: RiskIndicators
    applicability: str
    finding: str
    supporting_quote: str
    supporting_quotes: Optional[str] = None
    similarity_score: float
    score_1: str
    score_2: str
    score_3: str

class AgentOutput(BaseModel):
    status: Optional[str] = None # e.g. "no_relevant_provision"
    message: Optional[str] = None
    findings: List[Finding] = Field(default_factory=list)

class FinalReport(BaseModel):
    status: str # "Rejected" | "Review Needed"
    risk_level_eu_ai_act: str # "Low" | "Medium" | "High" | "Prohibited" | "NA"
    risk_level_gdpr: str # "Low" | "High" | "Critical" | "NA"
    report_markdown: Optional[str] = None
    triggering_articles: Optional[List[Dict[str, Any]]] = None
