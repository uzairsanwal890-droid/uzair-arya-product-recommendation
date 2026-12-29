import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.basket import basket_matrix
from src.generator import BUNDLES, CATEGORY, catalogue, generate
from src.recommenders import (compare, evaluate, mine, recommend,
                              recovery_rate, similarity)

st.set_page_config(page_title="UZAIR ARYA | Product Recommendation System",
                   page_icon="🛒", layout="wide")
st.markdown("""<style>
.hero {padding:1.6rem 1.8rem; border-radius:18px; color:white; margin-bottom:1rem;
background:linear-gradient(115deg,#142d4e 0%,#245b65 100%);}
.hero h1 {margin:0; font-size:2.35rem;}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>UZAIR ARYA</h1><p>Product Recommendation '
            'System · Market Basket Analysis · Hardware Store</p></div>',
            unsafe_allow_html=True)
st.image("https://images.unsplash.com/photo-1542838132-92c53300491e"
         "?auto=format&fit=crop&w=1800&q=85", use_container_width=True)


@st.cache_data
def load():
    data = generate()
    return data, basket_matrix(data)


data, matrix = load()
st.sidebar.header("Recommendation Settings")
algorithm = st.sidebar.selectbox("Choose algorithm", ["FP-Growth", "Apriori"])
support = st.sidebar.slider("Minimum support", .01, .10, .02, .005)
confidence = st.sidebar.slider("Minimum confidence", .10, 1.0, .30, .05)
lift = st.sidebar.slider("Minimum lift", 1.0, 5.0, 1.5, .1)
month = st.sidebar.slider("Month (seasonal filter)", 1, 12, 1)
freq, rules = st.cache_data(mine)(matrix, algorithm, support, confidence, lift)

t1, t2, t3, t4 = st.tabs(["🛍️ Product Recommendations", "📊 Data Analysis",
                          "📦 Product Catalogue", "ℹ️ About Project"])
with t1:
    selected = st.multiselect("Search and select products", list(matrix.columns))
    if st.button("Get Recommendations", type="primary"):
        if not selected:
            st.warning("Please select at least one product first.")
        else:
            found = recommend(rules, similarity(matrix), selected, month)
            if found:
                result = pd.DataFrame(found, columns=["Product", "Evidence"])
                st.dataframe(result, hide_index=True, use_container_width=True)
                st.download_button("Download CSV", result.to_csv(index=False),
                                   "uzair_arya_recommendations.csv")
            else:
                st.info("No recommendations found.")

with t2:
    a, b, c = st.columns(3)
    a.metric("Baskets", len(matrix))
    b.metric("Customers", data["customer"].nunique())
    c.metric("Bundle recovery", f"{recovery_rate(freq, BUNDLES):.0%}")
    plots = [
        ("Top 10 products", data["item"].value_counts().head(10), "barh"),
        ("Basket size distribution",
         data.groupby("basket").size().value_counts().sort_index(), "bar"),
        ("Baskets per month",
         data.groupby(data["date"].dt.month)["basket"].nunique(), "line"),
        ("Category share", data["item"].map(CATEGORY).value_counts(), "pie"),
    ]
    for title, series, kind in plots:
        fig, ax = plt.subplots()
        series.plot(kind=kind, ax=ax, title=title)
        st.pyplot(fig)
        plt.close(fig)
    st.subheader("Top 10 rules")
    for r in rules.head(10).itertuples():
        st.write(f"Customers who buy {', '.join(r.antecedents)} also buy "
                 f"{', '.join(r.consequents)} ({r.confidence:.0%} of the time, "
                 f"lift {r.lift:.2f}, support {r.support:.3f}).")
    if st.button("Run evaluation and algorithm comparison"):
        st.dataframe(evaluate(data), hide_index=True)
        st.dataframe(compare(matrix), hide_index=True)

with t3:
    items = catalogue()
    text = st.text_input("Search catalogue")
    if text:
        items = items[items["name"].str.contains(text, case=False, regex=False)]
    st.dataframe(items, hide_index=True, use_container_width=True)

with t4:
    st.write("**UZAIR ARYA - Product Recommendation System** for a hardware "
             "store, using synthetic data.")
    st.table(pd.DataFrame([
        ("lift < 1.5", "drop rule", "weak link"),
        ("confidence < 0.3", "drop rule", "unreliable"),
        ("item already in basket", "hide", "no repeat"),
        ("more than 5 results", "cut to 5", "avoid overload"),
        ("month is July or August", "hide Paint, Primer", "monsoon"),
        ("item is Thinner", "never recommend", "flammable"),
    ], columns=["Condition", "Action", "Reason"]))

st.divider()
st.caption("UZAIR ARYA | Product Recommendation System")
