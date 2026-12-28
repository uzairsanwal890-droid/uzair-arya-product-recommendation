import random
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

# ------------------------------------------------------------
# UZAIR ARYA | Product Recommendation System
# ------------------------------------------------------------
st.set_page_config(
    page_title="UZAIR ARYA | Product Recommendation System",
    page_icon="🛒",
    layout="wide"
)

# A single grocery-related banner image. The app still works if the image host is unavailable.
BANNER_URL = (
    "https://images.unsplash.com/photo-1542838132-92c53300491e"
    "?auto=format&fit=crop&w=1800&q=85"
)

st.markdown("""
<style>
.main .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
.hero {
    padding: 1.6rem 1.8rem;
    border-radius: 18px;
    color: white;
    background: linear-gradient(115deg, #142d4e 0%, #245b65 100%);
    margin-bottom: 1rem;
}
.hero h1 {margin: 0; font-size: 2.35rem; letter-spacing: .5px;}
.hero p {margin: .35rem 0 0 0; opacity: .9; font-size: 1rem;}
.small-note {color: #687385; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><h1>UZAIR ARYA</h1>'
    '<p>Product Recommendation System · Market Basket Analysis</p></div>',
    unsafe_allow_html=True
)
try:
    st.image(BANNER_URL, use_container_width=True)
except Exception:
    st.info("Product Recommendation System")

# ------------------------------------------------------------
# 1. Create the same sample grocery dataset as the notebook.
#    This is synthetic/demo data, not real customer transactions.
# ------------------------------------------------------------
@st.cache_data(show_spinner="Preparing sample transaction dataset...")
def build_data():
    random.seed(42)
    np.random.seed(42)

    cats = {
        "Bakery": "Bread,Rusk,Buns,Cake,Biscuits,Paratha,Croissant,PizzaBase,Muffin,Sheermal",
        "Dairy": "Eggs,Milk,Yogurt,Butter,Cheese,Cream,Ghee,MilkPowder,Lassi,IceCream",
        "Pantry": "Rice,Flour,Sugar,Salt,Oil,Lentils,Chickpeas,Masala,Ketchup,Noodles",
        "Beverages": "Tea,Coffee,Juice,SoftDrink,Water,Squash,RoohAfza,GreenTea,EnergyDrink,Shake",
        "Household": "Detergent,Dishwash,Soap,Shampoo,Toothpaste,Toothbrush,Tissue,Bleach,Sponge,GarbageBags"
    }
    category = {p: c for c, s in cats.items() for p in s.split(",")}
    items = list(category)
    prices = {p: random.randrange(60, 1500, 10) for p in items}
    bundles = [
        (["Bread", "Eggs", "Milk"], .14),
        (["Tea", "Sugar", "Biscuits"], .10),
        (["Rice", "Masala", "Yogurt"], .08),
        (["Detergent", "Bleach"], .07),
        (["Toothpaste", "Toothbrush"], .06),
        (["RoohAfza", "Milk", "Sugar"], .06)
    ]

    days = sorted(random.choices(range(243), k=6000))
    rows = []
    for basket_id, day in enumerate(days):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(
            days=day, hours=random.randint(8, 21)
        )
        weekend = date.dayofweek >= 5
        basket = set(random.sample(
            items, random.randint(2, 7) if weekend else random.randint(1, 4)
        ))
        for group, probability in bundles:
            if "RoohAfza" in group and date.month < 4:
                continue
            if random.random() < probability * (1.4 if weekend else 1):
                basket.update(group)
        customer = random.randint(1, 300)
        rows.extend(
            [(basket_id, customer, date, item) for item in sorted(basket)]
        )

    transactions = pd.DataFrame(
        rows, columns=["basket", "customer", "date", "item"]
    )
    matrix = pd.crosstab(
        transactions["basket"], transactions["item"]
    ).gt(0)
    return transactions, matrix, category, prices

data, matrix, category, prices = build_data()
products = list(matrix.columns)

# ------------------------------------------------------------
# 2. Sidebar controls
# ------------------------------------------------------------
st.sidebar.header("Recommendation Settings")
algorithm = st.sidebar.selectbox("Choose algorithm", ["FP-Growth", "Apriori"])
min_support = st.sidebar.slider(
    "Minimum support", min_value=0.01, max_value=0.10,
    value=0.02, step=0.005
)
min_confidence = st.sidebar.slider(
    "Minimum confidence", min_value=0.10, max_value=1.00,
    value=0.30, step=0.05
)
min_lift = st.sidebar.slider(
    "Minimum lift", min_value=1.0, max_value=5.0,
    value=1.5, step=0.1
)

# ------------------------------------------------------------
# 3. Mine frequent itemsets and association rules
# ------------------------------------------------------------
@st.cache_data(show_spinner="Finding product relationships...")
def mine_rules(_matrix, algorithm_name, support, confidence, lift):
    if algorithm_name == "Apriori":
        frequent = apriori(
            _matrix, min_support=support, use_colnames=True
        )
    else:
        frequent = fpgrowth(
            _matrix, min_support=support, use_colnames=True
        )

    if frequent.empty:
        return frequent, pd.DataFrame()

    try:
        found = association_rules(
            frequent, metric="lift", min_threshold=lift
        )
    except ValueError:
        found = pd.DataFrame()

    if not found.empty:
        found = found[found["confidence"] >= confidence]
        found = found.sort_values(
            ["confidence", "lift"], ascending=False
        )
    return frequent, found

# Streamlit cache hashes the dataframe; keep the original dataset stable.
frequent_itemsets, rules = mine_rules(
    matrix, algorithm, min_support, min_confidence, min_lift
)

# ------------------------------------------------------------
# 4. Main page tabs
# ------------------------------------------------------------
tab_recommend, tab_analysis, tab_catalogue, tab_about = st.tabs([
    "🛍️ Product Recommendations",
    "📊 Data Analysis",
    "📦 Product Catalogue",
    "ℹ️ About Project"
])

with tab_recommend:
    st.subheader("Find products for your shopping basket")
    st.write(
        "Select products already in the customer's basket. "
        "The system will suggest related products learned from the sample transactions."
    )

    selected = st.multiselect(
        "Search and select products",
        options=products,
        placeholder="Type a product name, e.g. Bread, Eggs, Milk"
    )

    if st.button("Get Recommendations", type="primary", use_container_width=True):
        if not selected:
            st.warning("Please select at least one product first.")
        elif rules.empty:
            st.warning(
                "No rules matched these settings. Try lowering minimum support, "
                "confidence, or lift."
            )
        else:
            seen = set(selected)
            recommendations = []
            for rule in rules.itertuples():
                if rule.antecedents.issubset(set(selected)):
                    for item in sorted(rule.consequents):
                        if item not in seen and len(recommendations) < 10:
                            seen.add(item)
                            recommendations.append({
                                "Recommended product": item,
                                "Because customer selected": ", ".join(sorted(rule.antecedents)),
                                "Confidence (%)": round(rule.confidence * 100, 1),
                                "Lift": round(rule.lift, 2),
                                "Support": round(rule.support, 3)
                            })
                if len(recommendations) >= 10:
                    break

            if recommendations:
                result = pd.DataFrame(recommendations)
                st.success(f"Found {len(result)} recommendation(s).")
                st.dataframe(result, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download recommendations as CSV",
                    result.to_csv(index=False).encode("utf-8"),
                    file_name="uzair_arya_recommendations.csv",
                    mime="text/csv"
                )
            else:
                st.info(
                    "No matching recommendations were found for this basket. "
                    "Try selecting a different combination or adjusting the sidebar settings."
                )

    st.caption(
        "Note: Recommendations are based on the generated demonstration dataset. "
        "They are not live market or real customer predictions."
    )

with tab_analysis:
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baskets", f"{data['basket'].nunique():,}")
    c2.metric("Customers", f"{data['customer'].nunique():,}")
    c3.metric("Products", len(products))
    c4.metric("Frequent itemsets", len(frequent_itemsets))

    left, right = st.columns(2)
    with left:
        st.markdown("**Top 10 products**")
        top_products = data["item"].value_counts().head(10).sort_values()
        fig, ax = plt.subplots()
        top_products.plot(kind="barh", ax=ax)
        ax.set_xlabel("Transactions containing product")
        ax.set_ylabel("Product")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("**Baskets per month**")
        monthly = data.groupby(data["date"].dt.month)["basket"].nunique()
        fig, ax = plt.subplots()
        monthly.plot(kind="line", marker="o", ax=ax)
        ax.set_xlabel("Month")
        ax.set_ylabel("Number of baskets")
        ax.set_xticks(range(1, 9))
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Category share in transaction rows**")
    category_counts = data["item"].map(category).value_counts()
    fig, ax = plt.subplots()
    category_counts.plot(kind="pie", autopct="%1.1f%%", ax=ax, ylabel="")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**Top association rules**")
    if rules.empty:
        st.info("No association rules for the current sidebar settings.")
    else:
        display_rules = rules.head(10).copy()
        display_rules["If customer buys"] = display_rules["antecedents"].apply(
            lambda x: ", ".join(sorted(x))
        )
        display_rules["Recommend"] = display_rules["consequents"].apply(
            lambda x: ", ".join(sorted(x))
        )
        display_rules = display_rules[
            ["If customer buys", "Recommend", "support", "confidence", "lift"]
        ].rename(columns={
            "support": "Support",
            "confidence": "Confidence",
            "lift": "Lift"
        })
        st.dataframe(display_rules, use_container_width=True, hide_index=True)

with tab_catalogue:
    st.subheader("Product catalogue")
    catalogue = pd.DataFrame({
        "Product": products,
        "Category": [category[p] for p in products],
        "Sample price (PKR)": [prices[p] for p in products]
    })
    search_text = st.text_input("Search catalogue", placeholder="Type a product...")
    if search_text:
        catalogue = catalogue[
            catalogue["Product"].str.contains(search_text, case=False, na=False)
            | catalogue["Category"].str.contains(search_text, case=False, na=False)
        ]
    st.dataframe(catalogue, use_container_width=True, hide_index=True)
    st.caption(
        "Prices are randomly generated demonstration values, not current shop prices."
    )

with tab_about:
    st.subheader("About this project")
    st.write("""
    **UZAIR ARYA – Product Recommendation System** demonstrates Market Basket
    Analysis using frequent itemset mining and association rules.

    - **Apriori:** finds frequent combinations of products.
    - **FP-Growth:** finds frequent combinations using a compact pattern-growth approach.
    - **Support:** how often an item combination appears in all baskets.
    - **Confidence:** how often the recommended product appears when the selected products appear.
    - **Lift:** how much stronger the relationship is compared with independent purchases.
    """)
    st.warning(
        "This project currently uses synthetic sample transactions generated inside "
        "the app. Replace the data-generation section with your real CSV dataset "
        "if your assignment requires real transaction data."
    )

st.divider()
st.caption("UZAIR ARYA | Product Recommendation System")
