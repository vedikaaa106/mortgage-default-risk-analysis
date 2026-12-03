
from pydantic import BaseModel, ConfigDict
from typing import Optional


class BorrowerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    LOAN: Optional[float] = None
    MORTDUE: Optional[float] = None
    VALUE: Optional[float] = None
    REASON: Optional[str] = None
    JOB: Optional[str] = None
    YOJ: Optional[float] = None
    DEROG: Optional[float] = None
    DELINQ: Optional[float] = None
    CLAGE: Optional[float] = None
    NINQ: Optional[float] = None
    CLNO: Optional[float] = None
    DEBTINC: Optional[float] = None
