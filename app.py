import ast
import math
import os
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

# ==========================================
# 2. 구조별 전수 스크리닝 엔진
# ==========================================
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
    r_O = 1.40  # O^2- (CN=VI) Shannon 이온 반지름 (Å)

    pool = df_meta.copy()
    pool = pool[~pool["element"].isin(manual_exclude)]
    pool = pool[pool["cost_usd_kg"] <= max_cost]
    pool = pool[pool["carbon_grade"] <= max_carbon]
    pool = pool[pool["atomic_mass"] <= max_mass]
    if exclude_hazardous:
        pool = pool[~pool["is_hazardous"]]
    if exclude_high_supply_risk:
        pool = pool[pool["supply_risk"] != "High"]

    if fixed_A and fixed_A != "지정 안 함":
        pool_A = df_meta[df_meta["element"] == fixed_A]
    else:
        pool_A = pool

    pool_B = pool[pool["is_redox"]] if require_redox_B else pool
    results = []

    for _, row_a in pool_A.iterrows():
        el_a = row_a["element"]
        for ox_a in row_a["ox_states"]:
            for _, row_b in pool_B.iterrows():
                el_b = row_b["element"]
                if el_a == el_b:
                    continue
                for ox_b in row_b["ox_states"]:

                    # A. 페로브스카이트 (ABO3)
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
                            results.append({
                                "Formula": f"{el_a}{el_b}O3",
                                "Structure": "Perovskite (ABO3)",
                                "Oxidation": f"{el_a}({ox_a}+), {el_b}({ox_b}+)",
                                "Metric_1": f"t={t:.3f}",
                                "Metric_2": f"μ={mu:.3f}",
                                "Radii_Info": f"r_A(XII)={r_a:.2f}Å, r_B(VI)={r_b:.2f}Å, r_O={r_O:.2f}Å",
                                "Stability_Score": round(1 - abs(1.0 - t), 3),
                                "Est_Cost($/kg)": avg_cost,
                                "Carbon_Grade": avg_carbon
                            })

                    # B. 층상 산화물 (ABO2)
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
                            results.append({
                                "Formula": f"{el_a}{el_b}O2",
                                "Structure": "Layered Oxide (ABO2)",
                                "Oxidation": f"{el_a}({ox_a}+), {el_b}({ox_b}+)",
                                "Metric_1": f"rA/rB={ratio:.3f}",
                                "Metric_2": f"rA={r_a:.2f}Å, rB={r_b:.2f}Å",
                                "Radii_Info": f"r_A(VI)={r_a:.2f}Å, r_B(VI)={r_b:.2f}Å",
                                "Stability_Score": round(min(ratio / 1.5, 1.0), 3),
                                "Est_Cost($/kg)": avg_cost,
                                "Carbon_Grade": avg_carbon
                            })

                    # C. 스피넬 (AB2O4)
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
                            results.append({
                                "Formula": f"{el_a}{el_b}2O4",
                                "Structure": "Spinel (AB2O4)",
                                "Oxidation": f"{el_a}({ox_a}+), {el_b}({ox_b}+)",
                                "Metric_1": f"rA/rO={ra_o:.3f}",
                                "Metric_2": f"rB/rO={rb_o:.3f}",
                                "Radii_Info": f"r_A(IV)={r_a:.2f}Å, r_B(VI)={r_b:.2f}Å, r_O={r_O:.2f}Å",
                                "Stability_Score": round(1 - abs(0.5 - rb_o), 3),
                                "Est_Cost($/kg)": avg_cost,
                                "Carbon_Grade": avg_carbon
                            })

    res_df = pd.DataFrame(results)
    if not res_df.empty:
        res_df = res_df.sort_values(
            by=["Est_Cost($/kg)", "Stability_Score"],
            ascending=[True, False]
        ).reset_index(drop=True)
    return res_df

# ==========================================
# 3. Gemini API 합성 가이드 생성 (서버 Secrets 전용)
# ==========================================
def build_synthesis_prompt(row):
    return f"""
너는 무기재료 합성 및 결정화학 전문 R&D 연구원이다.
아래는 Python(pymatgen) 물리·화학 스크리닝과 산업·환경 제약 필터를 통과한 대체 신소재 후보 1건의 확정 수치다.
반드시 제공된 계산 수치를 그대로 인용하여, 실험실에서 바로 검토할 수 있는 합성 가이드를 한국어로 작성하라.

[스크리닝 확정 데이터]
- 후보 조성식: {row['Formula']}
- 목표 결정 구조: {row['Structure']}
- 확정 산화수 조합: {row['Oxidation']}
- 기하학적 지표: {row['Metric_1']}, {row['Metric_2']} ({row['Radii_Info']})
- 추정 원료 단가 지수: ${row['Est_Cost($/kg)']}/kg | 탄소발자국 등급: {row['Carbon_Grade']} / 5.0

[작성 규칙]
1. 임의로 산화수나 이온 반지름 수치를 변경하지 말 것.
2. 문헌에 잘 보고되지 않은 미보고·준안정 조합으로 판단되면, 그 사실을 첫 줄에 명확히 밝히고 실험적 추정치임을 표기할 것(할루시네이션 금지).
3. 아래 4개 섹션으로 구조화하여 간결하고 구체적으로 작성할 것.

[출력 형식]
### 1. 문헌 보고 여부 및 구조 안정성 진단
- 기존 보고 물질 여부(또는 미보고 신규 후보 여부) 판정
- 제공된 기하학적 지표({row['Metric_1']}, {row['Metric_2']})를 근거로 구조 왜곡, 2차상 형성, 양이온 혼합(Cation mixing) 또는 정상/역스피넬 분포 가능성 진단

### 2. 추천 전구체 및 합성 경로
- 현실적으로 조달 가능한 전구체 조합 (탄산염, 산화물, 질산염 등)
- 추천 합성법(고상법, 졸겔법, 공침법 중 택 1 및 선정 이유)
- 제안 소성 온도 범위(°C), 유지 시간, 열처리 분위기(Air / O2 / Ar 등)

### 3. 실험실 합성 리스크 및 제어 포인트
- 원소 특성에 따른 리스크 (휘발성, 수분 민감도, 목표 산화수 유지 난이도, 불순물 상 생성)
- 이를 억제하기 위한 구체적 실험 팁 (예: 과량 투입, 다단 열처리, 분위기 제어)

### 4. 합성 성공 여부 검증 가이드 (XRD 분석 포인트)
- 목표 구조({row['Structure']}) 형성을 확인하기 위해 XRD에서 확인해야 할 핵심 피크/특징 및 대표 불순물 상
"""

def get_secret_api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", "").strip()
    except Exception:
        return ""

def generate_synthesis_guide(row):
    api_key = get_secret_api_key()
    if not api_key:
        raise ValueError("서버에 Gemini API 키가 설정되지 않았습니다. Streamlit Secrets를 확인해 주세요.")

    if api_key.startswith("AQ."):
        client = genai.Client(vertexai=True, api_key=api_key)
    else:
        client = genai.Client(api_key=api_key)

    prompt = build_synthesis_prompt(row)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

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
# 5. 사이드바 (쉬운 한글 라벨 + 도움말)
# ==========================================
with st.sidebar:
    st.subheader("탐색 조건")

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
# 6. 메인 화면 (제목 + 사용설명서 + 원클릭 예시 + 2개 탭)
# ==========================================
st.markdown("## 🧪 SubMat AI")
st.markdown(
    "비싸거나 유해한 원료를 뺀 대체 신소재, 실제로 만들 수 있는 조합만 먼저 걸러내고 실험실 합성법까지 정리해 드립니다."
)

with st.expander("📖 처음 오셨나요? 30초 사용설명서 & 용어 안내", expanded=False):
    st.markdown(
        """
        **1단계. 예시 버튼 누르기 (또는 왼쪽 조건 조절)**  
        아래 예시 버튼 3개 중 하나를 누르면 실무에서 자주 찾는 대체 소재 조건이 바로 적용됩니다. 왼쪽 메뉴에서 가격이나 뺄 원소를 직접 바꿀 수도 있습니다.

        **2단계. 그래프에서 좋은 후보 고르기 (`후보 탐색` 탭)**  
        실제 이온 크기와 전하 균형이 맞는 조합만 자동으로 걸러집니다. 그래프에서 **왼쪽 위에 있는 점일수록 원료가 저렴하면서도 구조가 안정적인 후보**입니다.

        **3단계. AI 합성 가이드 보기 (`AI 합성 가이드` 탭)**  
        마음에 드는 후보를 고르고 버튼을 누르면, 계산된 수치를 바탕으로 필요한 출발 원료·열처리 온도·실험 주의사항을 정리해 줍니다.

        ---
        **자주 나오는 용어**
        * **안정성 점수 (0 ~ 1):** 원자들의 크기가 결정 구조 안에 얼마나 딱 맞게 조립되는지 나타내는 점수입니다. `1`에 가까울수록 안정적입니다.
        * **추정 원가 / 탄소 등급:** 조합에 들어간 원료들의 평균 단가(`$/kg`)와 정련 시 탄소 배출 등급(`1`이 가장 친환경)입니다.
        * **기하 지표 (`t`, `μ`, `rA/rB` 등):** 결정화학에서 쓰는 실제 이온 반지름 비율 계산값입니다.
        """
    )

# 원클릭 예시 버튼
p1, p2, p3 = st.columns(3)
p1.button("☀️ 납 없는 페로브스카이트", use_container_width=True, on_click=apply_preset, args=("lead_free",))
p2.button("🔋 코발트 프리 배터리 양극재", use_container_width=True, on_click=apply_preset, args=("co_free_cathode",))
p3.button("💰 초저가 스피넬 산화물", use_container_width=True, on_click=apply_preset, args=("low_cost_spinel",))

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

if res_df.empty:
    st.warning("현재 조건을 모두 만족하는 조합이 없습니다. 왼쪽에서 단가 상한을 높이거나 제외 조건을 조금 풀어보세요.")
else:
    tab1, tab2 = st.tabs([f"📊 후보 탐색 ({len(res_df)}개)", "🤖 AI 합성 가이드"])

    # --- 탭 1: 차트 & 후보 표 ---
    with tab1:
        c1, c2, c3 = st.columns(3)
        c1.metric("통과 후보", f"{len(res_df)} 개")
        c2.metric("최저 추정 원가", f"${res_df['Est_Cost($/kg)'].min():.2f} / kg")
        c3.metric("최고 안정성 점수", f"{res_df['Stability_Score'].max():.3f}")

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
            hover_data={"Oxidation": True, "Metric_1": True, "Metric_2": True, "Est_Cost($/kg)": True, "Carbon_Grade": True},
            text="Formula",
            labels={
                "Est_Cost($/kg)": "추정 원가 ($/kg)",
                "Carbon_Grade": "탄소 등급",
                "Stability_Score": "구조 안정성 점수",
                "Oxidation": "산화수",
                "Metric_1": "지표 1",
                "Metric_2": "지표 2",
            },
            title=f"{st.session_state.structure_label} — 왼쪽 위일수록 저렴하고 안정적인 후보",
            color_continuous_scale="Viridis_r"
        )
        fig.update_traces(textposition="top center", marker=dict(size=12, line=dict(width=1, color="DarkSlateGrey")))
        fig.update_layout(height=420, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

        display_df = res_df[[
            "Formula", "Oxidation", "Metric_1", "Metric_2",
            "Stability_Score", "Est_Cost($/kg)", "Carbon_Grade"
        ]].rename(columns={
            "Formula": "조성식",
            "Oxidation": "산화수",
            "Metric_1": "기하 지표 1",
            "Metric_2": "기하 지표 2",
            "Stability_Score": "안정성 점수",
            "Est_Cost($/kg)": "추정 원가($/kg)",
            "Carbon_Grade": "탄소 등급"
        })
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    # --- 탭 2: AI 합성 가이드 ---
    with tab2:
        res_df["Label"] = res_df["Formula"] + "  |  " + res_df["Oxidation"] + " (" + res_df["Metric_1"] + ")"
        selected_label = st.selectbox("합성법을 확인할 후보 선택", res_df["Label"].tolist())
        selected_row = res_df[res_df["Label"] == selected_label].iloc[0]

        st.info(
            f"**{selected_row['Formula']}** ({selected_row['Oxidation']}) · "
            f"{selected_row['Metric_1']}, {selected_row['Metric_2']} · "
            f"추정 원가 ${selected_row['Est_Cost($/kg)']}/kg"
        )

        if st.button("✨ AI 합성 가이드 생성", type="primary"):
            with st.spinner("합성 경로와 실험 주의사항을 정리하는 중입니다..."):
                try:
                    guide_text = generate_synthesis_guide(selected_row)
                    st.session_state["last_guide"] = guide_text
                    st.session_state["last_guide_title"] = selected_row["Formula"]
                except Exception as e:
                    st.error(f"AI 호출 중 오류가 발생했습니다: {e}")

        if "last_guide" in st.session_state:
            st.caption(f"생성된 리포트: {st.session_state.get('last_guide_title', '')}")
            st.markdown(st.session_state["last_guide"])
