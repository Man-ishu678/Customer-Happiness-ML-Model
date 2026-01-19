from pydantic import BaseModel

class CustomerInput(BaseModel):
    User_Age: int
    Sex: int
    Plan_Duration_Months: int
    Monthly_Charge_USD: float
    Data_Usage_GB: float
    City_Los_Angeles: int = 0
    City_New_York: int = 0
    City_Miami: int = 0
    City_Houston: int = 0
