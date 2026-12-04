"""
EDI 835 — Remittance Advice Pydantic models.
Covers the three nested table levels used for denial analysis.
"""

from pydantic import BaseModel, Field
from typing import Optional, List


class PaymentLevel835(BaseModel):
    """cp_ prefix — one record per 835 batch received from payer."""

    cp_PayerName: Optional[str] = None
    cp_PaymentAmount: Optional[float] = None
    cp_PaymentMethod: Optional[str] = None
    cp_PayerID: Optional[str] = None
    cp_PayeeName: Optional[str] = None
    cp_TotalClaimCount: Optional[int] = None
    cp_TotalDeniedChargeAmount: Optional[float] = None
    cp_TotalClaimChargeAmount: Optional[float] = None
    cp_EffectiveDate: Optional[str] = None
    cp_CheckNumber: Optional[str] = None


class ClaimLevel835(BaseModel):
    """pc_ prefix — one record per claim in the remittance."""

    pc_ClaimID: str
    pc_ClaimStatus: str = Field(
        description="1=Primary, 2=Secondary, 3=Tertiary, 4=Denied, 19=Primary Forwarded, 22=Reversal"
    )
    pc_ClaimAmount: float
    pc_ClaimPaid: float
    pc_PatientResponsibility: Optional[float] = None
    pc_InsuranceType: Optional[str] = None  # Medicare / Medicaid / Commercial
    pc_StatementBegin: Optional[str] = None
    pc_StatementEnd: Optional[str] = None
    pc_ReceivedDate: Optional[str] = None
    pc_PriorAuthNum: Optional[str] = None
    pc_PatientLast: Optional[str] = None
    pc_PatientFirst: Optional[str] = None
    pc_RenderingID: Optional[str] = None  # Rendering provider NPI


class ServiceLine835(BaseModel):
    """pcl_ prefix — one record per procedure line within a claim."""

    pcl_ProcedureCode: Optional[str] = None
    pcl_ProcedureModifier1: Optional[str] = None
    pcl_ProcedureModifier2: Optional[str] = None
    pcl_ProcedureModifier3: Optional[str] = None
    pcl_ProcedureModifier4: Optional[str] = None
    pcl_ChargedAmount: Optional[float] = None
    pcl_PaidAmount: Optional[float] = None
    pcl_AllowedAmount: Optional[float] = None
    pcl_ServiceDate: Optional[str] = None
    pcl_RemarkCodes: Optional[str] = None
    pcl_UnitsCharged: Optional[float] = None
    pcl_UnitsPaid: Optional[float] = None


class AdjustmentLine835(BaseModel):
    """pcla_ prefix — MOST CRITICAL for denial analysis."""

    pcla_AdjustmentGroup: str = Field(description="CO / PR / OA / PI / CR")
    pcla_AdjustmentReason: str = Field(description="CARC code e.g. 16, 29, 50, 97")
    pcla_AdjustmentAmount: float
    pcla_AdjustmentQty: Optional[float] = None


class EDI835(BaseModel):
    """Complete EDI 835 — Remittance Advice document."""

    payment: Optional[PaymentLevel835] = None
    claim: ClaimLevel835
    service_lines: List[ServiceLine835] = []
    adjustments: List[AdjustmentLine835] = []