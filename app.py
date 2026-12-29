import streamlit as st

st.set_page_config(
    page_title="UZAIR ARYA - Hardware Store",
    page_icon="🔨",
    layout="wide"
)

# Hardware Store Banner
st.image(
    "https://images.unsplash.com/photo-1504148455328-c376907d081c"
    "?auto=format&fit=crop&w=1600&q=85",
    use_container_width=True
)

st.title("UZAIR ARYA")
st.subheader("Hardware Store Product Recommendation System")

# Keep existing project modules and recommendation logic.
from src.basket import basket_matrix
from src.generator import BUNDLES, CATEGORY, catalogue, generate
from src.recommenders import mine, recommend, recovery_rate, similarity

@st.cache_data
def load_data():
    data = generate()
    matrix = basket_matrix(data)
    return data, matrix

data, matrix = load_data()

st.sidebar.header("Recommendation Settings")
algorithm = st.sidebar.selectbox(
    "Algorithm", ["FP-Growth", "Apriori"]
)
support = st.sidebar.slider("Minimum Support", 0.01, 0.10, 0.02)
confidence = st.sidebar.slider("Minimum Confidence", 0.10, 1.0, 0.30)
lift = st.sidebar.slider("Minimum Lift", 1.0, 5.0, 1.5)

freq, rules = mine(matrix, algorithm, support, confidence, lift)

tab1, tab2, tab3 = st.tabs([
    "🛍️ Product Recommendations",
    "📊 Data Analysis",
    "📦 Product Catalogue"
])

with tab1:
    selected = st.multiselect(
        "Search and select products",
        list(matrix.columns)
    )

    if st.button("Get Recommendations"):
        if selected:
            results = recommend(
                rules,
                similarity(matrix),
                selected,
                1
            )

            if results:
                st.dataframe(
                    results,
                    use_container_width=True
                )
            else:
                st.info("No recommendations found.")
        else:
            st.warning("Please select products.")

with tab2:
    col1, col2, col3 = st.columns(3)

    col1.metric("Baskets", len(matrix))
    col2.metric("Customers", data["customer"].nunique())
    col3.metric(
        "Bundle Recovery",
        f"{recovery_rate(freq, BUNDLES):.0%}"
    )

    st.subheader("Top 10 Products")
    st.bar_chart(data["item"].value_counts().head(10))

    st.subheader("Basket Size Distribution")
    st.bar_chart(
        data.groupby("basket").size().value_counts().sort_index()
    )

    st.subheader("Baskets per Month")
    st.bar_chart(
        data.groupby(data["date"].dt.to_period("M"))["basket"].nunique()
    )

    st.subheader("Category Share")
    st.bar_chart(
        data["item"].map(CATEGORY).value_counts()
    )

with tab3:
    st.dataframe(
        catalogue(),
        use_container_width=True
    )

st.divider()
st.caption("UZAIR ARYA | Hardware Store Recommendation System")
