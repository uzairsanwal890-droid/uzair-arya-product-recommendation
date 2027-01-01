import base64
import html
from pathlib import Path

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

# Urdu name and picture symbol, in the same order as CATEGORY
INFO = dict(zip(CATEGORY, [x.split(":") for x in (
    "پینٹ:🎨,برش:🖌️,رولر:🖌️,ماسکنگ ٹیپ:🩹,پرائمر:🪣,پُٹی:🧴,تھنر:🧪,پینٹ ٹرے:🥘,ریگمال:📄,پُٹی چاقو:🔪,اینیمل پینٹ:🎨,وارنش:🍯,"
    "پی وی سی پائپ:🚰,ایلبو جوڑ:↪️,سالونٹ سیمنٹ:🧴,پانی کا نل:🚰,ٹیفلون ٹیپ:🧻,والو:🔧,ٹی جوڑ:🔩,شاور:🚿,لچکدار پائپ:➰,سنک ویسٹ:🕳️,پائپ کلیمپ:🗜️,"
    "بجلی کی تار:🧵,سوئچ:🎚️,ساکٹ:🔌,انسولیشن ٹیپ:⚫,ایل ای ڈی بلب:💡,ہولڈر:💡,بریکر:⚡,ایکسٹینشن بورڈ:🔌,پنکھے کا ریگولیٹر:🎛️,سوئچ بورڈ:🎛️,ٹیسٹر:🪛,"
    "پلائی ووڈ:🪵,پیچ:🔩,لکڑی کی گوند:🧴,کیل:📌,قبضے:🚪,دروازے کا ہینڈل:🚪,تالا:🔒,لکڑی کی آری:🪚,دراز کی سلائیڈ:🗄️,چھینی:⛏️,ناپنے کا فیتہ:📏,"
    "سیمنٹ:🧱,کرنڈی:🥄,بالٹی:🪣,ٹائل چپکانے والا مصالحہ:🧱,ٹائل گراؤٹ:⬜,اسپرٹ لیول:📐,بیلچہ:⛏️,تار کی جالی:🕸️,دستانے:🧤,حفاظتی عینک:🥽,ہتھوڑا:🔨"
).split(",")]))
IMAGES = Path(__file__).parent / "images"


@st.cache_data
def picture(name):
    """Photo from images/<name>.jpg|png if present, otherwise a symbol tile."""
    for ext, kind in (("jpg", "jpeg"), ("jpeg", "jpeg"), ("png", "png")):
        f = IMAGES / f"{name.lower().replace(' ', '_')}.{ext}"
        if f.exists():
            return f"data:image/{kind};base64," + base64.b64encode(f.read_bytes()).decode()
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96">'
           '<rect width="96" height="96" rx="16" fill="#fff1e0"/>'
           f'<text x="48" y="66" font-size="50" text-anchor="middle">{INFO[name][1]}</text></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


st.markdown("""<style>
.stButton button{width:100%;border-radius:10px;min-height:3.4rem}
.pic{display:block;width:84px;height:84px;object-fit:cover;border-radius:14px;margin:auto}
.wrap{overflow-x:auto;border:1px solid #e5e7eb;border-radius:12px}
.res{width:100%;min-width:900px;border-collapse:collapse;background:#fff;color:#1f2937}
.res th{background:#1f3a5f;color:#fff;padding:10px}
.res td{padding:8px 10px;border-top:1px solid #e5e7eb;text-align:center;vertical-align:middle}
.res img{width:52px;height:52px;object-fit:cover;border-radius:8px}
.Strong,.Good,.Weak{padding:3px 12px;border-radius:20px;font-weight:700}
.Strong{background:#d1fae5;color:#065f46}.Good{background:#fef3c7;color:#92400e}.Weak{background:#fee2e2;color:#991b1b}
.why{direction:rtl;text-align:right;min-width:220px;line-height:2}
@media(max-width:640px){[data-testid="stColumn"],[data-testid="column"]{min-width:calc(50% - 1rem)!important}}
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


def toggle(p):
    sel = st.session_state.sel
    st.session_state.sel = [x for x in sel if x != p] if p in sel else sel + [p]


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
    base = "، ".join(INFO[b][0] for b in r["base"])
    name = INFO[r["item"]][0]
    text = (f"جن خریداروں کی ٹوکری میں {base} تھا، ان میں سے {r['conf']:.0%} "
            f"ٹوکریوں میں {name} بھی تھا۔ ")
    text += (f"یہ عام اوسط سے {r['lift']:.1f} گنا ہے۔ " if r["lift"] > 1
             else "یہ عام اوسط سے زیادہ نہیں، اس لیے تعلق کمزور ہے۔ ")
    return text + ("یہ تجویز ایسوسی ایشن رول سے آئی ہے۔" if r["source"] == "rule"
                   else "اس کے لیے کوئی رول نہیں ملا، یہ مماثلت (Similarity) کی بنیاد پر ہے۔")


def table(rows):
    head = ["Rank", "Product", "Similarity (%)", "Confidence (%)", "Support (%)",
            "Lift", "Overall Score (%)", "Level", "Why Recommended"]
    out = "<div class='wrap'><table class='res'><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
    for n, r in enumerate(rows, 1):
        p = r["item"]
        out += (f"<tr><td><b>{n}</b></td><td><img src='{picture(p)}'><br><b>{html.escape(p)}</b><br>{INFO[p][0]}</td>"
                f"<td>{r['sim']*100:.1f}</td><td>{r['conf']*100:.1f}</td><td>{r['sup']*100:.1f}</td>"
                f"<td>{r['lift']:.2f}</td><td><b>{r['score']*100:.1f}</b></td>"
                f"<td><span class='{r['level']}'>{r['level']}</span></td>"
                f"<td><details><summary>کیوں؟</summary><div class='why'>{why(r)}</div></details></td></tr>")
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
    groups = list(dict.fromkeys(CATEGORY.values()))
    for group, tab in zip(groups, st.tabs(groups)):
        with tab:
            cols = st.columns(4)
            names = [p for p in CATEGORY if CATEGORY[p] == group]
            for i, p in enumerate(names):
                with cols[i % 4]:
                    on = p in selected
                    st.markdown(f"<img class='pic' src='{picture(p)}'>", unsafe_allow_html=True)
                    st.button(("✅ " if on else "") + label(p), key=f"b_{p}",
                              type="primary" if on else "secondary",
                              on_click=toggle, args=(p,))

    left, right = st.columns(2)
    go = left.button("Get Recommendations", type="primary")
    right.button("Clear selection", on_click=lambda: st.session_state.update(sel=[]))

    if go:
        if selected:
            sim = similarity(matrix)
            results = recommend(rules, sim, selected, 1)
            if results:
                rows = sorted((metrics(i, selected, sim) for i, _ in results),
                              key=lambda r: r["score"], reverse=True)
                st.markdown(table(rows), unsafe_allow_html=True)
                st.caption(
                    "Overall Score = 20% Support + 40% Confidence + 40% Similarity. "
                    "Strong: score 60%+ ; Good: 40% to below 60% ; Weak: below 40% "
                    "(or Lift 1 or less).")
                st.caption("یہ ایک مجموعی درجہ بندی کا اسکور ہے، خریداری کا حقیقی امکان نہیں۔")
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
