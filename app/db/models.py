"""
Database model: one `claims` table (CLAUDE.md §12).

Flat columns hold what the checks, statistics and filters need, so those
are plain indexed SQL queries. The raw 835/837 JSON is kept as well, so the
full claim can always be rebuilt and shown.

Deliberately NOT stored: the generator's `ground_truth`. It is the answer
key for evaluation; if it were in this table the analysis could (even by
accident) read it.
"""

from __future__ import annotations

from datetime import date
from typing import Optional

from sqlalchemy import JSON, Boolean, Date, Float, Index, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Claim(Base):
    __tablename__ = "claims"

    claim_id: Mapped[str] = mapped_column(String(40), primary_key=True)

    # Payer
    payer: Mapped[Optional[str]] = mapped_column(String(16))        # key: AETNA / CIGNA / UHC / MEDICARE; None if unknown
    payer_name: Mapped[Optional[str]] = mapped_column(String(80))   # as written on the claim
    insurance_type: Mapped[Optional[str]] = mapped_column(String(20))

    # Money and status (835)
    status: Mapped[Optional[str]] = mapped_column(String(4))         # pc_ClaimStatus; 4 = denied
    amount: Mapped[float] = mapped_column(Float)
    paid: Mapped[float] = mapped_column(Float)

    # Reason codes (835)
    carc: Mapped[Optional[str]] = mapped_column(String(8))           # main adjustment reason, see extract.py
    rarcs: Mapped[Optional[str]] = mapped_column(String(80))         # comma-separated remark codes

    # Dates
    service_from: Mapped[Optional[date]] = mapped_column(Date)
    service_to: Mapped[Optional[date]] = mapped_column(Date)
    received_date: Mapped[Optional[date]] = mapped_column(Date)

    # Services and diagnosis (837)
    cpt: Mapped[Optional[str]] = mapped_column(String(10))           # first service line
    cpts: Mapped[Optional[str]] = mapped_column(String(80))          # all lines, comma-separated
    modifier: Mapped[Optional[str]] = mapped_column(String(4))       # first line, first modifier
    principal_diagnosis: Mapped[Optional[str]] = mapped_column(String(12))

    # Patient and providers (837)
    subscriber_id: Mapped[Optional[str]] = mapped_column(String(32))
    patient_first: Mapped[Optional[str]] = mapped_column(String(60))
    patient_last: Mapped[Optional[str]] = mapped_column(String(60))
    rendering_npi: Mapped[Optional[str]] = mapped_column(String(10))
    billing_npi: Mapped[Optional[str]] = mapped_column(String(10))

    # Fields individual checks read
    prior_auth: Mapped[Optional[str]] = mapped_column(String(40))
    delay_reason: Mapped[Optional[str]] = mapped_column(String(4))
    frequency: Mapped[Optional[str]] = mapped_column(String(2))      # 1 original, 7 replacement, 8 void
    place_of_service: Mapped[Optional[str]] = mapped_column(String(4))

    # What happened afterwards (labels for recovery statistics)
    was_paid: Mapped[bool] = mapped_column(Boolean)
    outcome: Mapped[Optional[str]] = mapped_column(String(16))       # paid / recovered / written_off / pending
    appeal_submitted: Mapped[bool] = mapped_column(Boolean, default=False)
    appeal_outcome: Mapped[Optional[str]] = mapped_column(String(16))  # overturned / upheld / None

    # Raw documents
    raw_835: Mapped[dict] = mapped_column(JSON)
    raw_837: Mapped[dict] = mapped_column(JSON)

    __table_args__ = (
        Index("ix_claims_subscriber_id", "subscriber_id"),
        Index("ix_claims_payer", "payer"),
        Index("ix_claims_carc", "carc"),
        Index("ix_claims_cpt", "cpt"),
    )

    def __repr__(self) -> str:
        return f"<Claim {self.claim_id} {self.payer} cpt={self.cpt} carc={self.carc} paid={self.was_paid}>"
