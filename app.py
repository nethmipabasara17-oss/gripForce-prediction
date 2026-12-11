import base64
import io
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------
st.set_page_config(page_title="GripForce Prediction", page_icon="💪", layout="centered")

GENDER_CODE = {"Female": "F", "Male": "M"}   # the FAMD model was trained on F / M

# training-set gripForce mean / std per cluster (used to describe the result)
CLUSTER_STATS = {0: (26.0, 4.9), 1: (43.6, 7.0)}
MAX_GRIP = 70.0                               # gauge maximum (train max = 70.5)

# prince's FAMD.transform() re-computes gender proportions from the rows it is given,
# which is wrong for ONE user row. Use the training proportions instead
# (train_data_with_clusters.csv: 3974 F, 6735 M out of 10709 rows).
P_TRAIN = {"gender_F": 3974 / 10709, "gender_M": 6735 / 10709}


# --------------------------------
# BACKGROUND (transparent gym picture)
# --------------------------------
def gym_svg() -> str:
    """Self-contained gym scene (barbell, dumbbells, kettlebells, plates). The low
    opacity is baked into the drawing, so it stays faint on light AND dark themes."""
    o, g = "#ff7a00", "#8a8f98"

    def plate(x, y, r, c):
        return (f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'
                f'<circle cx="{x}" cy="{y}" r="{r * 0.22}" fill="none" stroke="#000" '
                f'stroke-opacity=".5" stroke-width="3"/>')

    def dumbbell(x, y, s=1.0, c=g):
        return (f'<g transform="translate({x},{y}) scale({s})" fill="{c}">'
                '<rect x="-70" y="-6" width="140" height="12" rx="6"/>'
                '<rect x="-92" y="-34" width="22" height="68" rx="6"/>'
                '<rect x="-112" y="-24" width="18" height="48" rx="5"/>'
                '<rect x="70" y="-34" width="22" height="68" rx="6"/>'
                '<rect x="94" y="-24" width="18" height="48" rx="5"/></g>')

    def kettlebell(x, y, s=1.0, c=o):
        return (f'<g transform="translate({x},{y}) scale({s})" fill="{c}">'
                f'<path d="M-38,-30 a38,38 0 0 1 76,0" fill="none" stroke="{c}" stroke-width="14"/>'
                '<circle cx="0" cy="22" r="52"/><rect x="-34" y="66" width="68" height="12" rx="5"/></g>')

    parts = [
        # barbell with plates (bottom)
        f'<g fill="{g}"><rect x="140" y="790" width="1320" height="16" rx="8"/>',
        '<rect x="300" y="730" width="30" height="136" rx="8"/><rect x="334" y="750" width="22" height="96" rx="6"/>',
        '<rect x="1270" y="730" width="30" height="136" rx="8"/><rect x="1244" y="750" width="22" height="96" rx="6"/></g>',
        # dumbbells
        dumbbell(260, 200, 1.5), dumbbell(1330, 330, 1.3, o), dumbbell(760, 90, 0.9),
        dumbbell(1130, 620, 1.1), dumbbell(180, 560, 1.0, o),
        # kettlebells
        kettlebell(1400, 130, 1.1), kettlebell(560, 560, 1.4, g), kettlebell(900, 380, 0.8),
        # weight plates
        plate(120, 380, 90, g), plate(1480, 560, 110, o), plate(720, 270, 60, o),
        plate(1000, 160, 50, g),
    ]
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" '
            'preserveAspectRatio="xMidYMid slice"><g opacity="0.11">' + "".join(parts) + '</g></svg>')


@st.cache_data
def background_css() -> str:
    """Use gym_bg.jpg / .jpeg / .png from the app folder if present (made transparent
    with Pillow); otherwise use the built-in gym drawing."""
    uri = None
    for name in ("gym_bg.jpg", "gym_bg.jpeg", "gym_bg.png"):
        path = Path(name)
        if path.exists():
            from PIL import Image
            img = Image.open(path).convert("RGBA")
            img.thumbnail((1600, 1600))
            img.putalpha(int(255 * 0.14))                # 14 % opaque = transparent look
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            break
    if uri is None:
        uri = "data:image/svg+xml;base64," + base64.b64encode(gym_svg().encode()).decode()
    return f"""
    <style>
    .stApp {{
        background-image: url("{uri}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    div[data-testid="stMetric"] {{ text-align: center; }}
    </style>
    """


st.markdown(background_css(), unsafe_allow_html=True)

# --------------------------------
# ANIMATIONS (small transparent iframes)
# --------------------------------
def show_html(html: str, height: int) -> None:
    """st.iframe on new Streamlit versions, components.html on older ones."""
    html = html.strip()
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height)


DUMBBELL = """
<g class="db">
  <rect x="-70" y="-6" width="140" height="12" rx="6" fill="#9aa0a8"/>
  <rect x="-92" y="-34" width="22" height="68" rx="6" fill="#ff7a00"/>
  <rect x="-112" y="-24" width="18" height="48" rx="5" fill="#e06a00"/>
  <rect x="70" y="-34" width="22" height="68" rx="6" fill="#ff7a00"/>
  <rect x="94" y="-24" width="18" height="48" rx="5" fill="#e06a00"/>
</g>
"""


def header_animation() -> None:
    """Small dumbbell doing bicep curls under the title."""
    show_html(f"""
    <style>
      body {{ margin:0; background:transparent; overflow:hidden; }}
      svg {{ display:block; margin:auto; }}
      .db {{ animation: curl 2.2s ease-in-out infinite; }}
      @keyframes curl {{ 0%,100% {{ transform: translate(0px,44px) rotate(-8deg) }}
                         50%    {{ transform: translate(0px,16px) rotate(8deg) }} }}
    </style>
    <svg width="300" height="80" viewBox="-150 0 300 80">{DUMBBELL}</svg>
    """, 85)


def result_animation(grip: float, cluster: int) -> None:
    """Barbell lift: more plates and faster reps for a stronger predicted grip,
    an animated gauge and a counting-up number."""
    mean, std = CLUSTER_STATS[cluster]
    z = (grip - mean) / std
    plates = 1 if z < -0.5 else 2 if z < 0.5 else 3 if z < 1.2 else 4
    pct = max(3.0, min(100.0, grip / MAX_GRIP * 100))
    dur = {1: 2.8, 2: 2.2, 3: 1.7, 4: 1.3}[plates]

    plate_svg = ""
    for i in range(plates):
        w, h = 14, 70 - i * 9
        for sign in (-1, 1):
            x = sign * (66 + i * 17) - (w if sign < 0 else 0)
            plate_svg += (f'<rect x="{x}" y="{-h / 2}" width="{w}" height="{h}" rx="4" '
                          f'fill="{"#ff7a00" if i % 2 == 0 else "#e06a00"}"/>')
    bar = '<rect x="-132" y="-6" width="264" height="12" rx="6" fill="#9aa0a8"/>'
    grips = ('<rect x="-26" y="-9" width="52" height="18" rx="4" fill="#5b6068"/>'
             '<rect x="-80" y="-9" width="3" height="18" fill="#cfd3d8"/>'
             '<rect x="77" y="-9" width="3" height="18" fill="#cfd3d8"/>')

    show_html(f"""
    <style>
      body {{ margin:0; background:transparent; font-family: sans-serif; overflow:hidden; }}
      .wrap {{ text-align:center; }}
      .lift {{ animation: lift {dur}s ease-in-out infinite; }}
      @keyframes lift {{ 0%,100% {{ transform: translateY(80px) }} 45%,55% {{ transform: translateY(8px) }} }}
      .spark {{ opacity:0; animation: spark {dur}s ease-in-out infinite; }}
      @keyframes spark {{ 0%,35% {{ opacity:0 }} 50% {{ opacity:1 }} 65%,100% {{ opacity:0 }} }}
      .gauge {{ width: 80%; max-width: 460px; height: 16px; margin: 6px auto 8px;
               background: rgba(128,128,128,.25); border-radius: 10px; overflow:hidden; }}
      .fill {{ height:100%; width:0; border-radius:10px;
              background: linear-gradient(90deg,#ffb347,#ff7a00,#e03c00);
              animation: grow 1.6s cubic-bezier(.2,.8,.2,1) forwards; }}
      @keyframes grow {{ to {{ width: {pct:.1f}% }} }}
      .badge {{ display:inline-block; background:#ff7a00; color:#fff; font-weight:700;
               padding:3px 14px; border-radius:14px; font-size:15px; }}
    </style>
    <div class="wrap">
      <svg width="360" height="150" viewBox="-180 -20 360 150">
        <g class="lift">{bar}{grips}{plate_svg}</g>
        <g class="spark" stroke="#ffb347" stroke-width="3" stroke-linecap="round">
          <line x1="-150" y1="22" x2="-168" y2="12"/><line x1="-150" y1="34" x2="-172" y2="34"/>
          <line x1="150" y1="22" x2="168" y2="12"/><line x1="150" y1="34" x2="172" y2="34"/>
        </g>
        <rect x="-160" y="118" width="320" height="6" rx="3" fill="rgba(128,128,128,.35)"/>
      </svg>
      <div class="gauge"><div class="fill"></div></div>
      <span class="badge" id="n">0.0 kg</span>
    </div>
    <script>
      const target = {grip:.2f}, el = document.getElementById('n'), t0 = performance.now();
      function tick(t) {{
        const k = Math.min(1, (t - t0) / 1600), e = 1 - Math.pow(1 - k, 3);
        el.textContent = (target * e).toFixed(1) + ' kg';
        if (k < 1) requestAnimationFrame(tick);
      }}
      requestAnimationFrame(tick);
    </script>
    """, 250)


# --------------------------------
# MODELS + PREDICTION
# --------------------------------
@st.cache_resource
def load_models():
    artifact = joblib.load("famd_kmeans_model.pkl")      # dict: famd, kmeans, ...
    model0 = joblib.load("cluster0_gripforce_best_model_SVR.joblib")
    model1 = joblib.load("cluster1_gripforce_best_model_SVR.joblib")
    return artifact, model0, model1


def famd_coordinates(x, famd, feature_cols):
    num_cols = [c for c in feature_cols if c != "gender"]
    x_num = x[num_cols].astype(float)
    x_num[:] = famd.num_scaler_.transform(x_num)

    onehot = pd.get_dummies(x[["gender"]].astype(str), dtype=float).reindex(
        columns=famd.one_hot_columns_, fill_value=0.0)
    p = pd.Series(P_TRAIN)[famd.one_hot_columns_]
    x_cat = onehot.sub(p, axis="columns").div(p ** 0.5, axis="columns")

    z = pd.concat([x_num, x_cat], axis=1).fillna(0.0)
    return super(type(famd), famd).row_coordinates(z)    # parent PCA projection


def predict_cluster(input_data, artifact):
    x = input_data[artifact["feature_cols"]].copy()
    x["gender"] = x["gender"].map(GENDER_CODE)
    coords = famd_coordinates(x, artifact["famd"], artifact["feature_cols"])
    return int(artifact["kmeans"].predict(coords)[0])


def predict_gripforce(input_data, cluster, model0, model1):
    model = model0 if cluster == 0 else model1
    x = input_data.drop(columns=["gender"]).copy()
    x["gender_M"] = (input_data["gender"].values == "Male").astype(float)
    return float(model.predict(x[model.feature_names_in_])[0])


# --------------------------------
# UI
# --------------------------------
st.title("💪 GripForce Prediction Platform")
st.write("Body Performance Cluster Classification and GripForce Prediction")
header_animation()

st.subheader("Enter Body Performance Measurements")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", min_value=18, max_value=70, value=30, step=1)
        gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
        height = st.number_input("Height (cm)", min_value=1.0, value=170.0, step=0.1)
        weight = st.number_input("Weight (kg)", min_value=1.0, value=70.0, step=0.1)
        body_fat = st.number_input("Body Fat (%)", min_value=0.0, value=20.0, step=0.1)

    with col2:
        situps = st.slider("Sit-ups Counts", min_value=0, max_value=80, value=30, step=1)
        diastolic = st.number_input("Diastolic", min_value=0.0, value=80.0, step=1.0)
        systolic = st.number_input("Systolic", min_value=0.0, value=120.0, step=1.0)
        sit_bend = st.number_input("Sit and Bend Forward (cm)", value=10.0, step=0.1)
        broad_jump = st.number_input("Broad Jump (cm)", min_value=0.0, value=180.0, step=0.1)

    submit = st.form_submit_button("Predict GripForce 🏋️", use_container_width=True)

if submit:
    try:
        input_data = pd.DataFrame({
            "age": [float(age)], "gender": [gender], "height_cm": [height],
            "weight_kg": [weight], "body fat_%": [body_fat], "diastolic": [diastolic],
            "systolic": [systolic], "sit and bend forward_cm": [sit_bend],
            "sit-ups counts": [float(situps)], "broad jump_cm": [broad_jump],
        })
        artifact, model0, model1 = load_models()
        cluster = predict_cluster(input_data, artifact)
        gripforce = predict_gripforce(input_data, cluster, model0, model1)

        st.divider()
        st.subheader("Prediction Results")
        c1, c2 = st.columns(2)
        c1.metric("Predicted Cluster", f"Cluster {cluster}")
        c2.metric("Predicted GripForce", f"{gripforce:.2f} kg")

        result_animation(gripforce, cluster)

        mean, std = CLUSTER_STATS[cluster]
        z = (gripforce - mean) / std
        level = ("below the typical" if z < -0.5 else "close to the typical" if z < 0.5
                 else "above the typical")
        st.success(f"GripForce prediction completed using the Cluster {cluster} SVR model. "
                   f"The predicted grip is {level} level for Cluster {cluster} "
                   f"(average {mean:.1f} kg).")
    except Exception as e:
        st.error(f"Prediction Error: {e}")