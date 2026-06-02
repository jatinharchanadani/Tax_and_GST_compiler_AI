import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate

# Load your API keys (Create a .env file with OPENAI_API_KEY=your_key_here)
load_dotenv()

 
# 1. DEFINE THE AGENT'S TOOLS
 

@tool
def lookup_cth_code(item_description: str) -> dict:
    """
    Looks up the 8-digit Customs Tariff Heading (CTH) code and duty rates for an item.
    Always use this tool to classify items before calculating duties.
    """
    # MVP Simulated Database - In reality, this would query a live customs database
    database = {
        "lithium-ion battery": {"cth": "85076000", "bcd_rate": 0.10, "igst_rate": 0.18, "anti_dumping": False},
        "cotton t-shirt": {"cth": "61091000", "bcd_rate": 0.20, "igst_rate": 0.05, "anti_dumping": False},
        "solar panels": {"cth": "85414300", "bcd_rate": 0.25, "igst_rate": 0.12, "anti_dumping": True} # Flagged for anti-dumping
    }
    
    # Simple search logic for the MVP
    for key, data in database.items():
        if key in item_description.lower():
            return {"item": item_description, "status": "Found", "data": data}
    
    return {"item": item_description, "status": "Not Found. Manual classification required."}

@tool
def calculate_customs_duty(assessable_value_inr: float, bcd_rate: float, igst_rate: float) -> dict:
    """
    Calculates the Basic Customs Duty (BCD), Integrated GST (IGST), and total landed cost.
    Formula: BCD = Value * rate. IGST = (Value + BCD + Social Welfare Surcharge) * rate.
    """
    # Social Welfare Surcharge is typically 10% of BCD in India
    bcd_amount = assessable_value_inr * bcd_rate
    sws_amount = bcd_amount * 0.10 
    
    value_for_igst = assessable_value_inr + bcd_amount + sws_amount
    igst_amount = value_for_igst * igst_rate
    
    total_duty = bcd_amount + sws_amount + igst_amount
    
    return {
        "Assessable Value (INR)": round(assessable_value_inr, 2),
        "Basic Customs Duty (BCD)": round(bcd_amount, 2),
        "Social Welfare Surcharge (SWS)": round(sws_amount, 2),
        "IGST": round(igst_amount, 2),
        "Total Duty Payable (INR)": round(total_duty, 2)
    }

tools = [lookup_cth_code, calculate_customs_duty]

 
# 2. SET UP THE AI BRAIN & PROMPT
 

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an elite Indian Customs Clearance and EXIM Compliance Agent. 
    Your job is to analyze unstructured commercial invoices.
    For every item identified:
    1. Look up the CTH code and duty rates using your tools.
    2. Calculate the exact duties payable using your tools.
    3. Flag any potential compliance violations (like anti-dumping duties).
    Respond strictly in a clean, professional manifest format."""),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

 
# 3. INITIALIZE AND RUN THE AGENT
 

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Simulated input from an OCR tool reading a Commercial Invoice
unstructured_invoice_text = """
COMMERCIAL INVOICE #99812
From: Shenzhen Electronics Co.
To: Mumbai Tech Imports Pvt Ltd.
Items:
1. 1000 units of Lithium-Ion Battery packs. Total Value: 500,000 INR.
2. 500 units of Solar Panels. Total Value: 1,200,000 INR.
Please process for Nhava Sheva port clearance.
"""

print("Initializing AI Customs Agent...\n")
response = agent_executor.invoke({"input": unstructured_invoice_text})

print("\n--- FINAL COMPLIANCE REPORT ---")
print(response['output'])