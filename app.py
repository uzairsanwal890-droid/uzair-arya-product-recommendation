import html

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

# Urdu name, in the same order as CATEGORY
INFO = dict(zip(CATEGORY, [x.split(":") for x in (
    "پینٹ:🎨,برش:🖌️,رولر:🖌️,ماسکنگ ٹیپ:🩹,پرائمر:🪣,پُٹی:🧴,تھنر:🧪,پینٹ ٹرے:🥘,ریگمال:📄,پُٹی چاقو:🔪,اینیمل پینٹ:🎨,وارنش:🍯,"
    "پی وی سی پائپ:🚰,ایلبو جوڑ:↪️,سالونٹ سیمنٹ:🧴,پانی کا نل:🚰,ٹیفلون ٹیپ:🧻,والو:🔧,ٹی جوڑ:🔩,شاور:🚿,لچکدار پائپ:➰,سنک ویسٹ:🕳️,پائپ کلیمپ:🗜️,"
    "بجلی کی تار:🧵,سوئچ:🎚️,ساکٹ:🔌,انسولیشن ٹیپ:⚫,ایل ای ڈی بلب:💡,ہولڈر:💡,بریکر:⚡,ایکسٹینشن بورڈ:🔌,پنکھے کا ریگولیٹر:🎛️,سوئچ بورڈ:🎛️,ٹیسٹر:🪛,"
    "پلائی ووڈ:🪵,پیچ:🔩,لکڑی کی گوند:🧴,کیل:📌,قبضے:🚪,دروازے کا ہینڈل:🚪,تالا:🔒,لکڑی کی آری:🪚,دراز کی سلائیڈ:🗄️,چھینی:⛏️,ناپنے کا فیتہ:📏,"
    "سیمنٹ:🧱,کرنڈی:🥄,بالٹی:🪣,ٹائل چپکانے والا مصالحہ:🧱,ٹائل گراؤٹ:⬜,اسپرٹ لیول:📐,بیلچہ:⛏️,تار کی جالی:🕸️,دستانے:🧤,حفاظتی عینک:🥽,ہتھوڑا:🔨"
).split(",")]))
st.markdown("""<style>
.wrap{overflow-x:auto;border:1px solid #e5e7eb;border-radius:12px}
.res{width:100%;min-width:640px;border-collapse:collapse;background:#fff;color:#1f2937}
.res th{background:#1f3a5f;color:#fff;padding:10px}
.res td{padding:8px 10px;border-top:1px solid #e5e7eb;text-align:center;vertical-align:middle}
.Strong,.Good,.Weak{padding:3px 12px;border-radius:20px;font-weight:700}
.Strong{background:#d1fae5;color:#065f46}.Good{background:#fef3c7;color:#92400e}.Weak{background:#fee2e2;color:#991b1b}
.res th:nth-child(2),.res td:nth-child(2){position:sticky;left:0;text-align:left}
.res td:nth-child(2){background:#fff}.res th:nth-child(2){background:#1f3a5f}
.res td,.res th{white-space:nowrap}
</style>""", unsafe_allow_html=True)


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


def label(p):
    return f"{p} — {INFO[p][0]}"


def metrics(item, selected, sim):
    """Real values counted from the basket matrix."""
    base, source = None, "similarity"
    if not rules.empty:
        match = rules[rules["antecedents"].map(lambda a: a <= set(selected))
                      & rules["consequents"].map(lambda c: item in c)]
        if not match.empty:
            base, source = sorted(match.iloc[0]["antecedents"]), "rule"
    if base is None:
        base = [sim.loc[selected, item].idxmax()]
    has_base = matrix[base].all(axis=1)
    sup = (has_base & matrix[item]).mean()
    conf = sup / has_base.mean()
    lf = conf / matrix[item].mean()
    s = sim.loc[selected, item].mean()
    score = 0.2 * sup + 0.4 * conf + 0.4 * s
    level = ("Weak" if lf <= 1 or score < 0.40
             else "Strong" if score >= 0.60 else "Good")
    return dict(item=item, base=base, source=source, sup=sup, conf=conf,
                lift=lf, sim=s, score=score, level=level)


def why(r):
    base = ", ".join(r["base"])
    urdu = "، ".join(INFO[b][0] for b in r["base"])
    item = r["item"]
    en = f"{r['conf']:.1%} of baskets with {base} also had {item}, {r['lift']:.2f} times the average."
    ur = (f"{urdu} والی {r['conf']:.1%} ٹوکریوں میں {INFO[item][0]} بھی تھا، "
          f"جو عام اوسط سے {r['lift']:.2f} گنا ہے۔")
    return en, ur


def table(rows):
    head = ["#", "Product", "Score", "Level", "Similarity", "Confidence", "Support", "Lift"]
    out = "<div class='wrap'><table class='res'><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
    for n, r in enumerate(rows, 1):
        p = r["item"]
        out += (f"<tr><td>{n}</td><td><b>{html.escape(p)}</b><br>{INFO[p][0]}</td>"
                f"<td><b>{r['score']:.1%}</b></td><td><span class='{r['level']}'>{r['level']}</span></td>"
                f"<td>{r['sim']:.1%}</td><td>{r['conf']:.1%}</td><td>{r['sup']:.1%}</td>"
                f"<td>{r['lift']:.2f}</td></tr>")
    return out + "</table></div>"


tab1, tab2, tab3 = st.tabs([
    "🛍️ Product Recommendations",
    "📊 Data Analysis",
    "📦 Product Catalogue"
])

with tab1:
    st.session_state.setdefault("sel", [])
    selected = st.multiselect(
        "Search and select products", list(matrix.columns),
        key="sel", format_func=label
    )
    go = st.button("Get Recommendations", type="primary")

    if go:
        if selected:
            sim = similarity(matrix)
            results = recommend(rules, sim, selected, 1)
            if results:
                rows = sorted((metrics(i, selected, sim) for i, _ in results),
                              key=lambda r: r["score"], reverse=True)
                st.markdown(table(rows), unsafe_allow_html=True)
                st.subheader("Why recommended?")
                for r in rows:
                    en, ur = why(r)
                    with st.expander(label(r["item"])):
                        st.write(en)
                        st.markdown(f"<p dir='rtl' style='line-height:2'>{ur}</p>", unsafe_allow_html=True)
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
        data.groupby(data["date"].dt.strftime("%Y-%m"))["basket"].nunique()
    )

    st.subheader("Category Share")
    st.bar_chart(
        data["item"].map(CATEGORY).value_counts()
    )

with tab3:
    cat = catalogue()
    cat.insert(2, "urdu_name", cat["name"].map(lambda p: INFO[p][0]))
    st.dataframe(cat, use_container_width=True, hide_index=True)

st.divider()
st.caption("UZAIR ARYA | Hardware Store Recommendation System")
