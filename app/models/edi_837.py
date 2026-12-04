"""
EDI 837 — Original Claim Submission Pydantic models.
"""

from pydantic import BaseModel, Field
from typing import Optional, List


class ClaimHeader837(BaseModel):
    """ec_ prefix — claim header with patient, provider, payer, diagnosis."""

    ec_ClaimNo: str = Field(description="Joins to 835 pc_ClaimID")
    ec_Amount: Optional[float] = None
    ec_PlaceOfService: Optional[str] = None
    ec_PayerName: Optional[str] = None
    ec_PayerID: Optional[str] = None
    ec_InsuranceType: Optional[str] = None
    ec_PrincipalDiagnosis: Optional[str] = None
    ec_Diag2: Optional[str] = None
    ec_Diag3: Optional[str] = None
    ec_Diag4: Optional[str] = None
    ec_Diag5: Optional[str] = None
    ec_BillProvNPI: Optional[str] = None
    ec_RendProvNPI: Optional[str] = None
    ec_ServiceDateFrom: Optional[str] = None
    ec_ServiceDateTo: Optional[str] = None
    ec_PriorAuthorization: Optional[str] = None
    ec_TypeOfBill: Optional[str] = None
    ec_ClaimFrequency: Optional[str] = Field(
        None, description="1=Original, 7=Replacement, 8=Void"
    )
    ec_DelayReasonCode: Optional[str] = None
    ec_PatientRelationship: Optional[str] = None
    ec_SubscriberID: Optional[str] = None
    ec_AdmissionDate: Optional[str] = None
    ec_PatientStatus: Optional[str] = None
    ec_RendProvSpecialty: Optional[str] = None


class ServiceLine837(BaseModel):
    """cd_ prefix — individual procedure line on the claim."""

    cd_ProcedureCode: Optional[str] = None
    cd_Modifier1: Optional[str] = None
    cd_Modifier2: Optional[str] = None
    cd_Modifier3: Optional[str] = None
    cd_Modifier4: Optional[str] = None
    cd_Amount: Optional[float] = None
    cd_Quantity: Optional[float] = None
    cd_DiagPointer1: Optional[str] = None
    cd_DiagPointer2: Optional[str] = None
    cd_PlaceOfService: Optional[str] = None
    cd_ServiceDateFrom: Optional[str] = None
    cd_ServiceDateTo: Optional[str] = None
    cd_RevenueCode: Optional[str] = None
    cd_PriorAuthNo: Optional[str] = None


class EDI837(BaseModel):
    """Complete EDI 837 — Original Claim Submission."""

    claim_header: ClaimHeader837
    service_lines: List[ServiceLine837] = []