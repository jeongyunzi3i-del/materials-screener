import ast
import math
import os
import time
import pandas as pd
import plotly.express as px
import streamlit as st
from pymatgen.core import Species, Element
from google import genai

# ==========================================
# 페이지 기본 설정
# ==========================================
st.set_page_config(
    page_title="SubMat AI | 대체 신소재 탐색",
    page_icon="🧪",
    layout="wide"
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================
# 1. 원소 메타데이터 로드 (35개 원소 내장 + CSV 우선)
# ==========================================
DEFAULT_ELEMENTS_DATA = [
    ("Li", [1], 18.0, False, 3, "High", False),
    ("Na", [1], 3.0, False, 1, "Low", False),
    ("K",  [1], 4.0, False, 1, "Low", False),
    ("Mg", [2], 3.5, False, 3, "Medium", False),
    ("Ca", [2], 3.0, False, 2, "Low", False),
    ("Sr", [2], 7.0, False, 2, "Medium", False),
    ("Ba", [2], 5.0, False, 2, "Medium", False),
    ("Al", [3], 2.5, False, 3, "Low", False),
    ("Ga", [3], 280.0, False, 4, "High", False),
    ("In", [3], 250.0, False, 4, "High", False),
    ("Sn", [2, 4], 28.0, False, 2, "Medium", True),
    ("Pb", [2, 4], 2.2, True,  2, "Low", True),
    ("Bi", [3, 5], 12.0, False, 3, "Medium", True),
    ("Sc", [3], 1500.0, False, 5, "High", False),
    ("Ti", [3, 4], 12.0, False, 4, "Low", True),
    ("V",  [3, 4, 5], 35.0, False, 4, "Medium", True),
    ("Cr", [3, 4], 10.0, True,  3, "Medium", True),
    ("Mn", [2, 3, 4], 2.5, False, 2, "Low", True),
    ("Fe", [2, 3], 0.5, False, 1, "Low", True),
    ("Co", [2, 3], 32.0, False, 4, "High", True),
    ("Ni", [2, 3], 18.0, False, 3, "Medium", True),
    ("Cu", [1, 2], 9.0, False, 2, "Low", True),
    ("Zn", [2], 3.0, False, 2, "Low", False),
    ("Y",  [3], 30.0, False, 4, "High", False),
    ("Zr", [4], 35.0, False, 3, "Medium", False),
    ("Nb", [4, 5], 45.0, False, 4, "High", True),
    ("Mo", [4, 5, 6], 42.0, False, 4, "Medium", True),
    ("Cd", [2], 3.5, True,  3, "Low", False),
    ("La", [3], 4.5, False, 4, "High", False),
    ("Ce", [3, 4], 4.5, False, 4, "High", True),
    ("Ta", [5], 180.0, False, 5, "High", False),
    ("W",  [4, 6], 38.0, False, 4, "High", True),
    ("Si", [4], 2.5, False, 2, "Low", False),
    ("Ge", [4], 1400.0, False, 5, "High", False),
    ("Sb", [3, 5], 14.0, True,  3, "High", True),
]

@st.cache_data
def load_metadata():
    if os.path.exists("elements_meta.csv"):
        df = pd.read_csv("elements_meta.csv")
        df["ox_states"] = df["ox_states"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else x
        )
    else:
        df = pd.DataFrame(
            DEFAULT_ELEMENTS_DATA,
            columns=[
                "element", "ox_states", "cost_usd_kg", "is_hazardous",
                "carbon_grade", "supply_risk", "is_redox"
            ]
        )
    df["atomic_mass"] = df["element"].apply(lambda x: round(Element(x).atomic_mass, 2))
    return df

@st.cache_data
def get_radius(el, oxi, cn_roman):
    """요청한 배위수(CN)의 실제 Shannon 반지름만 엄격하게 조회"""
    sp = Species(el, oxi)
    try:
        r = sp.get_shannon_radius(cn=cn_roman)
        if r:
            return float(r)
    except Exception:
        pass
    try:
        r = sp.get_shannon_radius(cn=cn_roman, spin="High Spin")
        if r:
            return float(r)
    except Exception:
        pass
    return None

def carbon_badge(grade):
    if grade <= 2.2:
        return f"🟢 친환경 ({grade})"
    elif grade <= 3.5:
        return f"🟡 보통 ({grade})"
    return f"🔴 높음 ({grade})"

def supply_badge(risk_a, risk_b):
    order = {"Low": 1, "Medium": 2, "High": 3}
    worst = max(order.get(risk_a, 2), order.get(risk_b, 2))
    if worst == 1:
        return "🟢 구하기 쉬움"
    elif worst == 2:
        return "🟡 보통"
    return "🔴 수급 불안"

# ==========================================
# 2. 물리·화학 평가 엔진 (단일 조합 & 전수 탐색 공용)
# ==========================================
def evaluate_pair(row_a, row_b, structure_type):
    r_O = 1.40
    el_a, el_b = row_a["element"], row_b["element"]
    matches = []

    for ox_a in row_a["ox_states"]:
        for ox_b in row_b["ox_states"]:
            if structure_type == "Perovskite":
                if ox_a + ox_b != 6:
                    continue
                r_a = get_radius(el_a, ox_a, "XII")
                r_b = get_radius(el_b, ox_b, "VI")
                if not r_a or not r_b:
                    continue
                t = (r_a + r_O) / (math.sqrt(2) * (r_b + r_O))
                mu = r_b / r_O
                if 0.80 <= t <= 1.05 and 0.41 <= mu <= 0.73:
                    avg_cost = round((row_a["cost_usd_kg"] + row_b["cost_usd_kg"]) / 2, 2)
                    avg_carbon = round((row_a["carbon_grade"] + row_b["carbon_grade"]) / 2, 2)
                    matches.append({
                        "Formula": f"{el_a}{el_b}O3",
                        "Structure": "Perovskite (ABO3)",
                        "Oxidation": f"{el_a}({ox_a}+), {el_b}({ox_b}+)",
                        "Metric_1": f"t={t:.3f}",
                        "Metric_2": f"μ={mu:.3f}",
                        "Radii_Info": f"r_A(XII)={r_a:.2f}Å, r_B(VI)={r_b:.2f}Å, r_O={r_O:.2f}Å",
                        "Stability_Score": round(1 - abs(1.0 - t), 3),
                        "Est_Cost($/kg)": avg_cost,
                        "Carbon_Grade": avg_carbon,
                        "Carbon_Badge": carbon_badge(avg_carbon),
                        "Supply_Badge": supply_badge(row_a["supply_risk"], row_b["supply_risk"]),
                        "Is_Hazardous": bool(row_a["is_hazardous"] or row_b["is_hazardous"]),
                    })

            elif structure_type == "Layered_Oxide":
                if ox_a + ox_b != 4:
                    continue
                r_a = get_radius(el_a, ox_a, "VI")
                r_b = get_radius(el_b, ox_b, "VI")
                if not r_a or not r_b:
                    continue
                ratio = r_a / r_b
                if ratio >= 1.15:
                    avg_cost = round((row_a["cost_usd_kg"] + row_b["cost_usd_kg"]) / 2, 2)
                    avg_carbon = round((row_a["carbon_grade"] + row_b["carbon_grade"]) / 2, 2)
                    matches.append({
                        "Formula": f"{el_a}{el_b}O2",
                        "Structure": "Layered Oxide (ABO2)",
                        "Oxidation": f"{el_a}({ox_a}+), {el_b}({ox_b}+)",
                        "Metric_1": f"rA/rB={ratio:.3f}",
                        "Metric_2": f"rA={r_a:.2f}Å, rB={r_b:.2f}Å",
                        "Radii_Info": f"r_A(VI)={r_a:.2f}Å, r_B(VI)={r_b:.2f}Å",
                        "Stability_Score": round(min(ratio / 1.5, 1.0), 3),
                        "Est_Cost($/kg)": avg_cost,
                        "Carbon_Grade": avg_carbon,
                        "Carbon_Badge": carbon_badge(avg_carbon),
                        "Supply_Badge": supply_badge(row_a["supply_risk"], row_b["supply_risk"]),
                        "Is_Hazardous": bool(row_a["is_hazardous"] or row_b["is_hazardous"]),
                    })

            elif structure_type == "Spinel":
                if ox_a + 2 * ox_b != 8:
                    continue
                r_a = get_radius(el_a, ox_a, "IV")
                r_b = get_radius(el_b, ox_b, "VI")
                if not r_a or not r_b:
                    continue
                ra_o = r_a / r_O
                rb_o = r_b / r_O
                if 0.225 <= ra_o <= 0.732 and 0.38 <= rb_o <= 0.732:
                    avg_cost = round((row_a["cost_usd_kg"] + 2 * row_b["cost_usd_kg"]) / 3, 2)
                    avg_carbon = round((row_a["carbon_grade"] + 2 * row_b["carbon_grade"]) / 3, 2)
                    matches.append({
                        "Formula": f"{el_a}{el_b}2O4",
                        "Structure": "Spinel (AB2O4)",
                        "Oxidation": f"{el_a}({ox_a}+), {el_b}({ox_b}+)",
                        "Metric_1": f"rA/rO={ra_o:.3f}",
                        "Metric_2": f"rB/rO={rb_o:.3f}",
                        "Radii_Info": f"r_A(IV)={r_a:.2f}Å, r_B(VI)={r_b:.2f}Å, r_O={r_O:.2f}Å",
                        "Stability_Score": round(1 - abs(0.5 - rb_o), 3),
                        "Est_Cost($/kg)": avg_cost,
                        "Carbon_Grade": avg_carbon,
                        "Carbon_Badge": carbon_badge(avg_carbon),
                        "Supply_Badge": supply_badge(row_a["supply_risk"], row_b["supply_risk"]),
                        "Is_Hazardous": bool(row_a["is_hazardous"] or row_b["is_hazardous"]),
                    })
    return matches

@st.cache_data
def screen_structures(
    df_meta,
    structure_type,
    fixed_A,
    manual_exclude,
    max_cost,
    exclude_hazardous,
    max_carbon,
    exclude_high_supply_risk,
    max_mass,
    require_redox_B
):
    pool = df_meta.copy()
    pool = pool[~pool["element"].isin(manual_exclude)]
    pool = pool[pool["cost_usd_kg"] <= max_cost]
    pool = pool[pool["carbon_grade"] <= max_carbon]
    pool = pool[pool["atomic_mass"] <= max_mass]
    if exclude_hazardous:
        pool = pool[~pool["is_hazardous"]]
    if exclude_high_supply_risk:
        pool = pool[pool["supply_risk"] != "High"]

    pool_A = df_meta[df_meta["element"] == fixed_A] if (fixed_A and fixed_A != "지정 안 함") else pool
    pool_B = pool[pool["is_redox"]] if require_redox_B else pool

    results = []
    for _, row_a in pool_A.iterrows():
        for _, row_b in pool_B.iterrows():
            if row_a["element"] == row_b["element"]:
                continue
            results.extend(evaluate_pair(row_a, row_b, structure_type))

    res_df = pd.DataFrame(results)
    if not res_df.empty:
        res_df = res_df.sort_values(
            by=["Est_Cost($/kg)", "Stability_Score"],
            ascending=[True, False]
        ).reset_index(drop=True)
    return res_df

# ==========================================
# 3. Gemini API 스트리밍 합성 가이드 (서버 Secrets 전용)
# ==========================================
def build_synthesis_prompt_from_row(row):
    return f"""
너는 무기재료 합성 및 결정화학 전문 R&D 연구원이다.
아래 확정 수치를 그대로 인용해 실험실용 합성 가이드를 한국어로 작성하라.

[확정 데이터]
- 조성식: {row['Formula']} ({row['Structure']})
- 산화수: {row['Oxidation']}
- 기하 지표: {row['Metric_1']}, {row['Metric_2']} ({row['Radii_Info']})
- 추정 원가: ${row['Est_Cost($/kg)']}/kg | 탄소 등급: {row['Carbon_Grade']}/5.0

[규칙]
- 산화수·반지름 수치를 임의로 바꾸지 말 것.
- 미보고·준안정 조합이면 첫 줄에 명시할 것.
- 각 섹션은 2~3줄 이내 불릿으로 핵심만 간결하게 작성할 것.

### 1. 문헌 보고 여부 및 구조 안정성
### 2. 추천 전구체 및 합성 조건 (합성법·온도·분위기)
### 3. 실험 리스크 및 제어 팁
### 4. XRD 검증 포인트
"""

def build_custom_synthesis_prompt(formula, goal_note):
    return f"""
너는 무기재료 합성 및 결정화학 전문 R&D 연구원이다.
사용자가 직접 입력한 대체 신소재 후보의 실험실 합성 가이드를 한국어로 작성하라.

[사용자 입력]
- 목표 조성식: {formula}
- 대체 목적/메모: {goal_note if goal_note.strip() else "없음"}

[규칙]
- 실제로 안정하게 합성 가능한 조성인지 먼저 판정하고, 미보고·불안정 조합이면 첫 줄에 명확히 밝힐 것.
- 각 섹션은 2~3줄 이내 불릿으로 핵심만 간결하게 작성할 것.

### 1. 결정 구조 및 합성 가능성 판정
### 2. 추천 전구체 및 합성 조건 (합성법·온도·분위기)
### 3. 실험 리스크 및 제어 팁
### 4. XRD 검증 포인트
"""

def get_secret_api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", "").strip()
    except Exception:
        return ""

def stream_gemini(prompt):
    api_key = get_secret_api_key()
    if not api_key:
        raise ValueError("서버에 Gemini API 키가 설정되지 않았습니다. Streamlit Secrets를 확인해 주세요.")

    client = genai.Client(vertexai=False, api_key=api_key)

    last_err = None
    for attempt in range(2):
        try:
            response = client.models.generate_content_stream(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )
            for chunk in response:
                if chunk.text:
                    yield chunk.text
            return
        except Exception as e:
            last_err = e
            if ("503" in str(e) or "UNAVAILABLE" in str(e)) and attempt == 0:
                time.sleep(2)
                continue
            raise e
    if last_err:
        raise last_err

# ==========================================
# 4. 상태 초기화 & 원클릭 예시 프리셋
# ==========================================
df_meta = load_metadata()
all_elements = df_meta["element"].tolist()

structure_map = {
    "페로브스카이트 (ABO₃)": "Perovskite",
    "층상 산화물 (ABO₂)": "Layered_Oxide",
    "스피넬 (AB₂O₄)": "Spinel",
}

DEFAULTS = {
    "structure_label": "페로브스카이트 (ABO₃)",
    "fixed_A": "지정 안 함",
    "manual_exclude": ["Pb", "Co"],
    "max_cost": 35.0,
    "max_carbon": 4,
    "max_mass": 150.0,
    "exclude_hazardous": True,
    "exclude_high_supply_risk": True,
    "require_redox_B": False,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

def apply_preset(preset_name):
    if preset_name == "lead_free":
        st.session_state.structure_label = "페로브스카이트 (ABO₃)"
        st.session_state.fixed_A = "지정 안 함"
        st.session_state.manual_exclude = ["Pb", "Co"]
        st.session_state.max_cost = 35.0
        st.session_state.max_carbon = 4
        st.session_state.max_mass = 150.0
        st.session_state.exclude_hazardous = True
        st.session_state.exclude_high_supply_risk = True
        st.session_state.require_redox_B = False
    elif preset_name == "co_free_cathode":
        st.session_state.structure_label = "층상 산화물 (ABO₂)"
        st.session_state.fixed_A = "Li"
        st.session_state.manual_exclude = ["Co", "Pb"]
        st.session_state.max_cost = 35.0
        st.session_state.max_carbon = 4
        st.session_state.max_mass = 150.0
        st.session_state.exclude_hazardous = True
        st.session_state.exclude_high_supply_risk = True
        st.session_state.require_redox_B = True
    elif preset_name == "low_cost_spinel":
        st.session_state.structure_label = "스피넬 (AB₂O₄)"
        st.session_state.fixed_A = "지정 안 함"
        st.session_state.manual_exclude = ["Co", "Pb"]
        st.session_state.max_cost = 15.0
        st.session_state.max_carbon = 3
        st.session_state.max_mass = 100.0
        st.session_state.exclude_hazardous = True
        st.session_state.exclude_high_supply_risk = True
        st.session_state.require_redox_B = False

# ==========================================
# 5. 사이드바 (자동 탐색 필터)
# ==========================================
with st.sidebar:
    st.subheader("자동 탐색 조건")

    st.selectbox(
        "찾을 재료 구조",
        list(structure_map.keys()),
        key="structure_label",
        help="태양전지·센서(페로브스카이트), 배터리 양극재(층상 산화물), 촉매·자성체(스피넬) 중 원하는 결정 구조를 고릅니다."
    )
    st.slider(
        "원료 단가 상한 ($/kg)",
        5.0, 300.0, step=5.0,
        key="max_cost",
        help="이 가격보다 비싼 원소는 후보에서 자동으로 제외합니다."
    )
    st.multiselect(
        "직접 뺄 원소",
        all_elements,
        key="manual_exclude",
        help="예: 코발트(Co)나 납(Pb)처럼 쓰기 싫은 원소를 직접 지정해 제외합니다."
    )
    st.checkbox(
        "독성·환경 규제 원소 빼기",
        key="exclude_hazardous",
        help="납(Pb), 카드뮴(Cd), 크롬(Cr), 안티모니(Sb) 등 유해 물질 규제(EU RoHS) 대상 원소를 자동으로 제외합니다."
    )
    st.checkbox(
        "특정 국가 편중·수급 불안 원소 빼기",
        key="exclude_high_supply_risk",
        help="코발트(Co), 희토류 등 생산국이 편중되어 수급 위험이 큰 원소를 제외합니다."
    )

    with st.expander("⚙️ 세부 조건 더 보기"):
        st.selectbox(
            "필수로 넣을 원소 (A 자리 고정)",
            ["지정 안 함"] + all_elements,
            key="fixed_A",
            help="리튬 배터리처럼 특정 원소(예: Li)를 반드시 포함해야 할 때 선택합니다."
        )
        st.slider(
            "탄소 배출 등급 상한 (1:친환경 ~ 5:높음)",
            1, 5,
            key="max_carbon",
            help="원료를 채굴·정련할 때 탄소 배출이 적은 원소만 남깁니다."
        )
        st.slider(
            "무거운 원소 제외 (원자량 상한)",
            50.0, 210.0, step=10.0,
            key="max_mass",
            help="가벼운 소재가 필요할 때 원자량이 큰 원소를 걸러냅니다."
        )
        st.checkbox(
            "배터리 충·방전 가능 원소만 쓰기",
            key="require_redox_B",
            help="산화수가 여러 개로 바뀔 수 있어(Redox 활성) 배터리 양극재나 촉매로 작동하는 원소만 B 자리에 넣습니다."
        )

# ==========================================
# 6. 메인 화면 (제목 + 사용설명서 + 3개 탭)
# ==========================================
st.markdown("## 🧪 SubMat AI")
st.markdown(
    "기존 소재의 비싸거나 유해한 원소를 저렴하고 친환경적인 원소로 바꿀 수 있는지 계산하고, 실험실 합성법까지 정리해 드립니다."
)

with st.expander("📖 처음 오셨나요? 30초 사용설명서", expanded=False):
    st.markdown(
        """
        * **탭 1 (대체 후보 자동 탐색):** 왼쪽 조건에 맞는 저렴하고 안정적인 대체 조합을 자동으로 쭉 뽑아줍니다. 그래프 **왼쪽 위**에 있을수록 싸고 안정적인 후보입니다.
        * **탭 2 (직접 원소 조합 테스트):** 내가 직접 A·B 원소를 골라 끼워 넣고, 실제로 결정이 만들어지는지·가격과 친환경 등급은 어떤지 바로 확인합니다.
        * **탭 3 (AI 합성 가이드):** 자동 탐색된 후보나 내가 직접 입력한 조성식(예: `LiFePO4`, `BaTiO3`)의 출발 원료·열처리 온도·주의사항을 정리해 줍니다.
        """
    )

# 스크리닝 실행
structure_type = structure_map[st.session_state.structure_label]
res_df = screen_structures(
    df_meta=df_meta,
    structure_type=structure_type,
    fixed_A=st.session_state.fixed_A,
    manual_exclude=tuple(st.session_state.manual_exclude),
    max_cost=st.session_state.max_cost,
    exclude_hazardous=st.session_state.exclude_hazardous,
    max_carbon=st.session_state.max_carbon,
    exclude_high_supply_risk=st.session_state.exclude_high_supply_risk,
    max_mass=st.session_state.max_mass,
    require_redox_B=st.session_state.require_redox_B
)

tab1, tab2, tab3 = st.tabs([
    f"📊 1. 대체 후보 자동 탐색 ({len(res_df)}개)",
    "🔬 2. 직접 원소 조합 테스트",
    "🤖 3. AI 합성 가이드"
])

# ==========================================
# 탭 1: 대체 후보 자동 탐색 (차트 + 읽기 쉬운 표)
# ==========================================
with tab1:
    p1, p2, p3 = st.columns(3)
    p1.button("☀️ 납 없는 페로브스카이트", use_container_width=True, on_click=apply_preset, args=("lead_free",))
    p2.button("🔋 코발트 프리 배터리 양극재", use_container_width=True, on_click=apply_preset, args=("co_free_cathode",))
    p3.button("💰 초저가 스피넬 산화물", use_container_width=True, on_click=apply_preset, args=("low_cost_spinel",))

    if res_df.empty:
        st.warning("현재 조건을 모두 만족하는 조합이 없습니다. 왼쪽에서 단가 상한을 높이거나 제외 조건을 조금 풀어보세요.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("통과 후보", f"{len(res_df)} 개")
        c2.metric("최저 추정 원가", f"${res_df['Est_Cost($/kg)'].min():.2f} / kg")
        c3.metric("최고 안정성 점수", f"{res_df['Stability_Score'].max():.2f} / 1.00")

        x_choice = st.radio(
            "그래프 가로축 기준",
            ["추정 원가 ($/kg)", "탄소 등급 (낮을수록 친환경)"],
            horizontal=True
        )
        x_col = "Est_Cost($/kg)" if x_choice.startswith("추정") else "Carbon_Grade"
        c_col = "Carbon_Grade" if x_col == "Est_Cost($/kg)" else "Est_Cost($/kg)"

        fig = px.scatter(
            res_df,
            x=x_col,
            y="Stability_Score",
            color=c_col,
            hover_name="Formula",
            hover_data={"Oxidation": True, "Metric_1": True, "Est_Cost($/kg)": True, "Carbon_Grade": True},
            text="Formula",
            labels={
                "Est_Cost($/kg)": "추정 원가 ($/kg)",
                "Carbon_Grade": "탄소 등급",
                "Stability_Score": "구조 안정성 (1에 가까울수록 안정)",
                "Oxidation": "산화수",
                "Metric_1": "구조 지표",
            },
            title=f"{st.session_state.structure_label} — 왼쪽 위일수록 싸고 안정적인 후보",
            color_continuous_scale="Viridis_r"
        )
        fig.update_traces(textposition="top center", marker=dict(size=12, line=dict(width=1, color="DarkSlateGrey")))
        fig.update_layout(height=400, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

        # 가독성 개선된 표
        st.markdown("#### 📋 추천 대체 후보 목록 (저렴한 순)")
        clean_df = pd.DataFrame({
            "조성식": res_df["Formula"],
            "원소 상태": res_df["Oxidation"],
            "구조 안정성": res_df["Stability_Score"],
            "추정 원가": res_df["Est_Cost($/kg)"],
            "친환경(탄소)": res_df["Carbon_Badge"],
            "수급 난이도": res_df["Supply_Badge"],
            "물리 계산 근거": res_df["Metric_1"] + ", " + res_df["Metric_2"],
        })

        st.dataframe(
            clean_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "조성식": st.column_config.TextColumn("조성식", width="small"),
                "원소 상태": st.column_config.TextColumn("이온 산화수", help="전하 균형이 맞는 산화수 조합"),
                "구조 안정성": st.column_config.ProgressColumn(
                    "구조 안정성",
                    help="1.00에 가까울수록 원자 크기가 구조에 딱 맞음",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
                "추정 원가": st.column_config.NumberColumn(
                    "추정 원가",
                    help="원료 평균 단가 (USD/kg)",
                    format="$%.1f / kg",
                ),
                "친환경(탄소)": st.column_config.TextColumn("친환경(탄소)", help="1에 가까울수록 저탄소 원료"),
                "수급 난이도": st.column_config.TextColumn("수급 난이도", help="특정 국가 편중 위험도"),
                "물리 계산 근거": st.column_config.TextColumn("물리 계산 근거", help="Shannon 이온 반지름 기반 계산값"),
            }
        )

# ==========================================
# 탭 2: 직접 원소 조합 테스트 (원소 치환 시뮬레이터)
# ==========================================
with tab2:
    st.markdown("원하는 결정 구조에 **A 자리·B 자리 원소를 직접 골라 끼워 넣고**, 실제로 만들 수 있는 조합인지 바로 테스트해 보세요.")

    col_s, col_a, col_b = st.columns(3)
    custom_struct_label = col_s.selectbox("목표 결정 구조", list(structure_map.keys()), key="custom_struct")
    custom_a = col_a.selectbox("A 자리 원소", all_elements, index=all_elements.index("Ca"), key="custom_a")
    custom_b = col_b.selectbox("B 자리 원소", all_elements, index=all_elements.index("Ti"), key="custom_b")

    if custom_a == custom_b:
        st.warning("A 자리와 B 자리에 서로 다른 원소를 선택해 주세요.")
    else:
        row_a = df_meta[df_meta["element"] == custom_a].iloc[0]
        row_b = df_meta[df_meta["element"] == custom_b].iloc[0]
        custom_matches = evaluate_pair(row_a, row_b, structure_map[custom_struct_label])

        if not custom_matches:
            st.error(
                f"❌ **{custom_a} + {custom_b}** 조합은 **{custom_struct_label}** 구조의 "
                "전하 균형 또는 이온 크기(Shannon 반지름) 기준을 통과하지 못했습니다. 다른 원소로 바꿔서 테스트해 보세요."
            )
        else:
            best = custom_matches[0]
            st.success(f"✅ **{best['Formula']}** — 구조 형성 가능! ({best['Oxidation']}, {best['Metric_1']}, {best['Metric_2']})")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("구조 안정성", f"{best['Stability_Score']:.2f} / 1.00")
            m2.metric("추정 원가", f"${best['Est_Cost($/kg)']:.1f} / kg")
            m3.metric("친환경(탄소)", best["Carbon_Badge"])
            m4.metric("수급 난이도", best["Supply_Badge"])

            if best["Is_Hazardous"]:
                st.warning("⚠️ 주의: 유해 규제 대상 원소(Pb, Cd, Cr, Sb 등)가 포함되어 있습니다.")

            if st.button(f"✨ {best['Formula']} AI 합성 가이드 바로 생성", type="primary", key="btn_custom_pair"):
                try:
                    st.write_stream(stream_gemini(build_synthesis_prompt_from_row(best)))
                except Exception as e:
                    if "503" in str(e) or "UNAVAILABLE" in str(e):
                        st.warning("현재 Google AI 무료 서버에 접속자가 몰려 있습니다. 10~20초 뒤 다시 눌러주세요.")
                    else:
                        st.error(f"AI 호출 오류: {e}")

# ==========================================
# 탭 3: AI 합성 가이드 (탐색 후보 선택 OR 자유 입력)
# ==========================================
with tab3:
    mode = st.radio(
        "후보 선택 방식",
        ["자동 탐색된 후보에서 고르기", "원하는 조성식 직접 입력하기"],
        horizontal=True
    )

    if mode == "자동 탐색된 후보에서 고르기":
        if res_df.empty:
            st.info("자동 탐색된 후보가 없습니다. 왼쪽 조건을 완화하거나 '원하는 조성식 직접 입력하기'를 사용해 보세요.")
        else:
            res_df["Label"] = res_df["Formula"] + "  |  " + res_df["Oxidation"] + "  ($" + res_df["Est_Cost($/kg)"].astype(str) + "/kg)"
            selected_label = st.selectbox("합성법을 확인할 후보 선택", res_df["Label"].tolist())
            selected_row = res_df[res_df["Label"] == selected_label].iloc[0]

            st.info(
                f"**{selected_row['Formula']}** ({selected_row['Oxidation']}) · "
                f"안정성 {selected_row['Stability_Score']:.2f} · "
                f"추정 원가 ${selected_row['Est_Cost($/kg)']}/kg · "
                f"{selected_row['Carbon_Badge']} · {selected_row['Supply_Badge']}"
            )

            if st.button("✨ AI 합성 가이드 생성", type="primary", key="btn_screened"):
                try:
                    st.write_stream(stream_gemini(build_synthesis_prompt_from_row(selected_row)))
                except Exception as e:
                    if "503" in str(e) or "UNAVAILABLE" in str(e):
                        st.warning("현재 Google AI 무료 서버에 접속자가 몰려 있습니다. 10~20초 뒤 다시 눌러주세요.")
                    else:
                        st.error(f"AI 호출 오류: {e}")
    else:
        custom_formula = st.text_input(
            "합성할 조성식 직접 입력",
            placeholder="예: BaTiO3, LiFePO4, NaMnO2, LiNi0.8Mn0.1Al0.1O2"
        )
        custom_note = st.text_input(
            "대체 목적 또는 조건 (선택)",
            placeholder="예: 코발트(Co) 없이 저가로 합성하고 싶음"
        )

        if st.button("✨ 입력한 조성식 합성 가이드 생성", type="primary", key="btn_free_text"):
            if not custom_formula.strip():
                st.warning("조성식을 입력해 주세요.")
            else:
                try:
                    st.write_stream(stream_gemini(build_custom_synthesis_prompt(custom_formula.strip(), custom_note)))
                except Exception as e:
                    if "503" in str(e) or "UNAVAILABLE" in str(e):
                        st.warning("현재 Google AI 무료 서버에 접속자가 몰려 있습니다. 10~20초 뒤 다시 눌러주세요.")
                    else:
                        st.error(f"AI 호출 오류: {e}")
