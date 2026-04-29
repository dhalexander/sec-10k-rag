import streamlit as st
from system import RAGSystem

TICKERS = ["CPRT", "CTAS", "FRT", "JKHY", "LVS", "NVR", "SATS", "TECH", "ULTA"]
YEARS = [str(y) for y in range(2010, 2021)]


@st.cache_resource
def get_system() -> RAGSystem:
    return RAGSystem()


st.title("Financial Statement Q&A")
st.markdown("Ask questions about a company's 10-K filing.")

st.sidebar.header("Filter")
ticker = st.sidebar.selectbox("Company (Ticker)", TICKERS)
year = st.sidebar.selectbox("Year", YEARS, index=9)

query = st.text_input("Your question", placeholder="e.g. What were the main risks faced by the company?")
submit = st.button("Ask")

if submit:
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner(f"Searching {ticker} {year} 10-K..."):
            try:
                system = get_system()
                response, best_node = system.respond(query, ticker, year)

                st.subheader("Answer")
                st.write(response)

                if best_node:
                    with st.expander("Top retrieved chunk (for evaluation)"):
                        st.markdown(f"**Ticker:** {best_node.metadata.get('ticker', 'N/A')}")
                        st.markdown(f"**Year:** {best_node.metadata.get('year', 'N/A')}")
                        st.text(best_node.get_content()[:1000])

            except Exception as e:
                st.error(f"Something went wrong: {e}")
