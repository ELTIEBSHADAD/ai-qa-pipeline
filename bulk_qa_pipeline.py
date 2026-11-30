import streamlit as st
from google import genai
import pandas as pd

st.set_page_config(page_title="Bulk AI QA Pipeline", layout="wide")
st.title("🚀 Bulk AI QA & Evaluation Pipeline")

with st.sidebar:
    st.header("1. Setup")
    api_key = st.text_input("Gemini API Key", type="password")
    
    st.markdown("---")
    st.header("2. Upload Data")
    uploaded_file = st.file_uploader("Upload CSV", type="csv")
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Preview:")
        st.dataframe(df.head())
        
        prompt_col = st.selectbox("Select Prompt Column", df.columns)
        response_col = st.selectbox("Select AI Response Column", df.columns)

if uploaded_file is not None and api_key:
    if st.button("Run Bulk Evaluation", type="primary"):
        results = []
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Initialize the NEW client
        client = genai.Client(api_key=api_key)
        
        for index, row in df.iterrows():
            status_text.text(f"Evaluating row {index + 1} of {len(df)}...")
            
            qa_prompt = f"""
            You are an expert AI QA Evaluator. Evaluate the following response.
            Original Prompt: {row[prompt_col]}
            AI Response: {row[response_col]}
            
            Provide a rating from 1-10 for Accuracy. 
            State 'YES' or 'NO' if there is a Hallucination.
            Provide a brief 1-sentence justification.
            Format as: Rating | Hallucination | Justification
            """
            
            try:
                # Using the NEW Interactions API and the model you recommended
                interaction = client.interactions.create(
                    model="models/gemini-3.5-flash-lite",
                    input=qa_prompt
                )
                
                response_text = interaction.output_text
                
                parts = response_text.split('|')
                if len(parts) >= 2:
                    results.append({
                        "Accuracy_Score": parts[0].strip(),
                        "Hallucination_Flag": parts[1].strip(),
                        "QA_Notes": parts[2].strip() if len(parts) > 2 else ""
                    })
                else:
                     results.append({"Accuracy_Score": "Error", "Hallucination_Flag": "Error", "QA_Notes": response_text})
            except Exception as e:
                st.error(f"Failed at row {index}. Error: {str(e)}")
                results.append({"Accuracy_Score": "Error", "Hallucination_Flag": "Error", "QA_Notes": str(e)})
                break
                
            progress_bar.progress((index + 1) / len(df))
            
        status_text.text("Evaluation Complete!")
        
        if results and results[0].get("Accuracy_Score") == "Error":
            st.warning("Check the red error box above for details.")
        else:
            final_df = pd.concat([df, pd.DataFrame(results)], axis=1)
            st.dataframe(final_df)
            
            csv = final_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download QA Report as CSV",
                data=csv,
                file_name='qa_evaluation_report.csv',
                mime='text/csv',
            )