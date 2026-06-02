import streamlit as st
import json
import pandas as pd
import plotly.express as px
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List
from langchain_core.globals import set_llm_cache
from langchain_community.cache import SQLiteCache
from langchain_ollama import ChatOllama

load_dotenv()

 
# 1. UI CONFIGURATION
 
st.set_page_config(page_title="Startup GST AI Ledger", page_icon="💼", layout="wide")
st.title("💼 AI GST & ITC Interactive Ledger")
st.markdown("Enter your business details and transactions manually. The Llama-3.3 engine will instantly process your GST return, visualize your cash flow, and generate an exportable report.")

 
# 2. DEFINE THE PYDANTIC SCHEMAS (Must be defined BEFORE Section 3)
 
class GSTLineItem(BaseModel):
    item_name: str
    transaction_type: str
    mapped_hsn_sac_code: str
    gst_rate_percentage: float
    taxable_value_inr: float
    cgst_amount_inr: float
    sgst_amount_inr: float
    igst_amount_inr: float
    is_itc_blocked_sec_17_5: bool
    itc_explanation: str

class GSTReturnManifest(BaseModel):
    company_name: str
    company_gstin: str
    total_taxable_turnover_inr: float
    total_eligible_itc_inr: float
    total_blocked_itc_inr: float
    items: List[GSTLineItem]
    compliance_summary_notes: str

 
# 3. INITIALIZE CACHE & ROBUST LLM ENGINE
 
# 1. Activate Local Database Cache
set_llm_cache(SQLiteCache(database_path=".langchain.db"))

# 2. Define Primary Cloud AI (Groq)
primary_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, max_retries=1)

# 3. Define Local Offline Safety Net (Ollama running your downloaded llama3.2)
offline_fallback_llm = ChatOllama(model="llama3.2", temperature=0)

# 4. Chain them together: Try Groq first, fall back to local machine if offline
robust_llm = primary_llm.with_fallbacks([offline_fallback_llm])

# 5. Bind structure output (Now GSTReturnManifest is fully defined above!)
structured_llm = robust_llm.with_structured_output(GSTReturnManifest)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an elite Indian Chartered Accountant (CA) specializing in Startup Tax Compliance and the GST Act.
    Analyze the raw company details and manual transaction records provided by the user. 
    Map every line item to its correct HSN/SAC code and calculate the precise tax breakups.
    
    Tax Calculation Rules:
    - If location is 'Intra-State', split the GST amount evenly into CGST_amount and SGST_amount. IGST will be 0.
    - If location is 'Inter-State', the full GST amount goes into IGST_amount. CGST and SGST will be 0.
    
    Enforce Section 17(5) Blocked Credits strictly for inward purchases (food, team outings, passenger motor vehicles, or gym/health club memberships are BLOCKED)."""),
    ("human", "{compiled_input}")
])

agent_chain = prompt | structured_llm

 
# 4. MANUAL USER INPUT FIELDS (SIDEBAR)
 
with st.sidebar:
    st.header("🏢 Company Profile")
    comp_name = st.text_input("Company Name", value="My Awesome Startup Pvt Ltd")
    comp_gstin = st.text_input("GSTIN (15-Digit Number)", value="29AAAAA0000A1Z1")
    
    st.markdown("---")
    st.header("➕ Add Transaction")
    
    item_name = st.text_input("Item/Service Name", value="Office Laptops")
    t_type = st.selectbox("Transaction Type", ["Purchase (Inward Expense)", "Sale (Outward Revenue)"])
    base_val = st.number_input("Base Value (INR)", min_value=0.0, value=50000.0, step=1000.0)
    loc_type = st.selectbox("Supply Location", ["Intra-State (Same State)", "Inter-State (Different State)"])
    extra_details = st.text_area("Extra context for the AI", placeholder="e.g. bought food for an office party")

if "manual_ledger" not in st.session_state:
    st.session_state.manual_ledger = []

if st.sidebar.button("Add to Current Month Ledger"):
    new_entry = {
        "item_name": item_name,
        "type": "Inward" if "Purchase" in t_type else "Outward",
        "value": base_val,
        "location": "Intra-State" if "Intra" in loc_type else "Inter-State",
        "context": extra_details
    }
    st.session_state.manual_ledger.append(new_entry)
    st.sidebar.success(f"Added '{item_name}' to ledger!")

if st.session_state.manual_ledger:
    st.subheader("📋 Unprocessed Monthly Ledger Rows")
    st.table(st.session_state.manual_ledger)
    if st.button("Clear Ledger Rows", type="secondary"):
        st.session_state.manual_ledger = []
        st.rerun()

 
# 5. EXECUTION & VISUAL REPORTING
 
if st.session_state.manual_ledger:
    st.markdown("---")
    if st.button("Calculate Final GST & Filing Details", type="primary"):
        
        compiled_data = f"COMPANY NAME: {comp_name}\nCOMPANY GSTIN: {comp_gstin}\nTRANSACTIONS:\n{json.dumps(st.session_state.manual_ledger, indent=2)}"
        
        with st.spinner("Llama-3.3 CA Engine is building your tax sheets & charts..."):
            try:
                result = agent_chain.invoke({"compiled_input": compiled_data})
                
                st.success(f"✅ GST Assessment Complete for {result.company_name} ({result.company_gstin})")
                
                # --- TOP METRICS ROW ---
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Taxable Turnover", f"₹{result.total_taxable_turnover_inr:,.2f}")
                col2.metric("💰 Total Eligible ITC", f"₹{result.total_eligible_itc_inr:,.2f}")
                col3.metric("🛑 Blocked ITC (Lost Cash)", f"₹{result.total_blocked_itc_inr:,.2f}")
                
                # --- VISUAL DASHBOARD & EXPORT ROW ---
                st.markdown("---")
                chart_col, data_col = st.columns([1, 1])
                
                with chart_col:
                    st.subheader("📊 ITC Health Analytics")
                    chart_data = pd.DataFrame({
                        "Category": ["Eligible ITC (Claimable)", "Blocked ITC (Lost Cash)"],
                        "Amount (INR)": [result.total_eligible_itc_inr, result.total_blocked_itc_inr]
                    })
                    fig = px.pie(chart_data, values='Amount (INR)', names='Category', hole=0.5, color='Category',
                                 color_discrete_map={"Eligible ITC (Claimable)": "#28a745", "Blocked ITC (Lost Cash)": "#dc3545"})
                    st.plotly_chart(fig, use_container_width=True)
                
                with data_col:
                    st.subheader("💡 Strategic CA Recommendations")
                    st.info(result.compliance_summary_notes)
                    
                    st.subheader("📥 Export Filing Data")
                    st.write("Download your perfectly mapped GSTR-ready ledger.")
                    
                    df = pd.DataFrame([item.model_dump() for item in result.items])
                    csv_data = df.to_csv(index=False).encode('utf-8')
                    
                    st.download_button(
                        label="Download GSTR Excel/CSV Report",
                        data=csv_data,
                        file_name=f"{comp_name}_GST_Report.csv",
                        mime="text/csv",
                        type="primary"
                    )

                # --- LINE ITEM BREAKDOWN ---
                st.markdown("---")
                st.subheader("📦 Itemized Compliance Breakdown")
                for item in result.items:
                    badge = "📥 PURCHASE" if item.transaction_type.lower() == "inward" else "📤 SALE"
                    with st.expander(f"{badge} | {item.item_name} (HSN/SAC: {item.mapped_hsn_sac_code})"):
                        if item.is_itc_blocked_sec_17_5:
                            st.error("🛑 Blocked under Section 17(5)")
                        elif item.transaction_type.lower() == "inward":
                            st.success("✅ Eligible Input Credit")
                            
                        st.write(f"**Base Amount:** ₹{item.taxable_value_inr:,.2f} | **Tax Tier:** {item.gst_rate_percentage}%")
                        if item.igst_amount_inr > 0:
                            st.write(f"**IGST:** ₹{item.igst_amount_inr:,.2f}")
                        else:
                            st.write(f"**CGST:** ₹{item.cgst_amount_inr:,.2f} | **SGST:** ₹{item.sgst_amount_inr:,.2f}")
                        st.write(f"**Justification:** {item.itc_explanation}")
                    
            except Exception as e:
                st.error(f"Execution Error: {e}")