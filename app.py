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
    page_title="SubMat AI | 신소재 스크리닝 & 합성 가이드",
    page_icon="🧪",
    layout="wide"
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
    sp = Species(el, oxi)
    try:
        r = sp.get_shannon_radius(cn=cn_roman)
        return float(r) if r else None
    except Exception:
        try:
            r = sp.ionic_radius
            return float(r) if r else None
        except Exception:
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

                        if 0.80 <= t <= 1.00 and 0.41 <= mu <= 0.73:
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
                        if 0.225 <= ra_o <= 0.732 and 0.414 <= rb_o <= 0.732:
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
# 3. Gemini API 합성 가이드 프롬프트 (v3 최종 & v1 비교용)
# ==========================================
def build_synthesis_prompt(row, version="v3"):
    if version == "v1":
        # Process Book 전후 비교용 초기 단순 프롬프트
        return f"후보 물질 {row['Formula']}의 합성법을 알려줘."

    # v3 최종 시스템 프롬프트 (물리 지표 주입 + 구조 특이적 결함 진단 + 불확실성 명시)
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

def generate_synthesis_guide(api_key, row, prompt_version="v3"):
    client = genai.Client(api_key=api_key)
    prompt = build_synthesis_prompt(row, version=prompt_version)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

# ==========================================
# 4. Streamlit UI 구성
# ==========================================
df_meta = load_metadata()

st.title("🧪 SubMat AI: 산업·환경 제약 기반 신소재 스크리닝 & 합성 가이드")
st.markdown(
    "결정 구조의 물리·화학적 규칙(`pymatgen` Shannon 이온 반지름·전하 중성)과 "
    "산업 제약(원가·규제·탄소·공급망)을 먼저 전수 계산한 뒤, 통과한 후보에 대해서만 AI 합성 가이드를 생성합니다."
)

# API 키 자동 로드 (Streamlit Cloud Secrets 우선)
try:
    default_api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    default_api_key = ""

# --- 사이드바: 필터 설정 ---
with st.sidebar:
    st.header("1. 결정 구조 및 산업 필터")

    structure_map = {
        "페로브스카이트 (ABO₃)": "Perovskite",
        "층상 산화물 (ABO₂)": "Layered_Oxide",
        "스피넬 (AB₂O₄)": "Spinel",
    }
    structure_label = st.selectbox("목표 결정 구조", list(structure_map.keys()))
    structure_type = structure_map[structure_label]

    all_elements = df_meta["element"].tolist()
    default_fixed_idx = all_elements.index("Li") + 1 if structure_type == "Layered_Oxide" else 0
    fixed_A = st.selectbox(
        "A-site 원소 고정 (선택)",
        ["지정 안 함"] + all_elements,
        index=default_fixed_idx
    )

    manual_exclude = st.multiselect(
        "수동 제외 원소 (예: Co, Pb)",
        all_elements,
        default=["Co", "Pb"]
    )

    st.divider()
    max_cost = st.slider("원자재 단가 상한 (USD/kg)", 5.0, 300.0, 35.0, step=5.0)
    max_carbon = st.slider("탄소발자국 등급 상한 (1:저 ~ 5:고)", 1, 5, 3)
    max_mass = st.slider("원자량 상한 (경량화 필터)", 50.0, 210.0, 150.0, step=10.0)

    exclude_hazardous = st.checkbox("EU RoHS·유해 규제 원소 제외", value=True)
    exclude_high_supply_risk = st.checkbox("공급망 편중 고위험 원소 제외", value=True)
    require_redox_B = st.checkbox("B-site 다중 산화수(Redox 활성) 필수", value=(structure_type == "Layered_Oxide"))

    st.divider()
    st.header("2. AI 합성 가이드 설정")
    api_key = st.text_input(
        "Gemini API Key",
        value=default_api_key,
        type="password",
        help="Streamlit Secrets에 등록되어 있으면 자동 입력됩니다."
    )
    prompt_ver_label = st.radio(
        "프롬프트 버전 (Process Book 비교용)",
        ["v3 최종 (물리 지표 주입)", "v1 초기 (단순 질의 비교용)"],
        index=0
    )
    prompt_version = "v3" if prompt_ver_label.startswith("v3") else "v1"

# --- 메인 화면: 1단계 스크리닝 실행 ---
res_df = screen_structures(
    df_meta=df_meta,
    structure_type=structure_type,
    fixed_A=fixed_A,
    manual_exclude=tuple(manual_exclude),
    max_cost=max_cost,
    exclude_hazardous=exclude_hazardous,
    max_carbon=max_carbon,
    exclude_high_supply_risk=exclude_high_supply_risk,
    max_mass=max_mass,
    require_redox_B=require_redox_B
)

st.subheader(f"📊 1단계: 물리·산업 스크리닝 결과 — {structure_label}")

if res_df.empty:
    st.warning("현재 조건을 모두 만족하는 후보가 없습니다. 사이드바에서 단가·탄소 상한이나 제외 조건을 완화해 보세요.")
else:
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("통과 후보 수", f"{len(res_df)} 개")
    col_m2.metric("최저 추정 원료 단가", f"${res_df['Est_Cost($/kg)'].min():.2f} / kg")
    col_m3.metric("최고 구조 안정성 점수", f"{res_df['Stability_Score'].max():.3f}")

    # Plotly 트레이드오프 차트
    x_axis_option = st.radio(
        "트레이드오프 차트 X축 기준 선택",
        ["Est_Cost($/kg)", "Carbon_Grade"],
        horizontal=True
    )

    fig = px.scatter(
        res_df,
        x=x_axis_option,
        y="Stability_Score",
        color="Carbon_Grade" if x_axis_option == "Est_Cost($/kg)" else "Est_Cost($/kg)",
        hover_name="Formula",
        hover_data=["Oxidation", "Metric_1", "Metric_2", "Est_Cost($/kg)", "Carbon_Grade"],
        text="Formula",
        title="원가·탄소 vs 기하학적 안정성 트레이드오프 (좌측 상단일수록 최적 후보)",
        color_continuous_scale="Viridis_r"
    )
    fig.update_traces(textposition="top center", marker=dict(size=12, line=dict(width=1, color="DarkSlateGrey")))
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)

    # 후보 테이블 표시
    display_cols = [
        "Formula", "Oxidation", "Metric_1", "Metric_2",
        "Stability_Score", "Est_Cost($/kg)", "Carbon_Grade"
    ]
    st.dataframe(res_df[display_cols], use_container_width=True, hide_index=True)

    # --- 메인 화면: 2단계 AI 합성 가이드 ---
    st.divider()
    st.subheader("🤖 2단계: 선택 후보 AI 합성 가이드 & 실험 리스크 진단")

    res_df["Label"] = res_df["Formula"] + " | " + res_df["Oxidation"] + " (" + res_df["Metric_1"] + ")"
    selected_label = st.selectbox("합성 가이드를 생성할 후보를 선택하세요", res_df["Label"].tolist())
    selected_row = res_df[res_df["Label"] == selected_label].iloc[0]

    with st.expander("선택 후보의 물리·산업 검증 요약 보기"):
        st.write(f"- **조성 / 산화수:** `{selected_row['Formula']}` ({selected_row['Oxidation']})")
        st.write(f"- **기하학 지표:** {selected_row['Metric_1']}, {selected_row['Metric_2']} ({selected_row['Radii_Info']})")
        st.write(f"- **추정 원료 단가 / 탄소 등급:** ${selected_row['Est_Cost($/kg)']}/kg | {selected_row['Carbon_Grade']} / 5.0")

    if st.button("✨ AI 합성 가이드 생성", type="primary"):
        if not api_key:
            st.error("사이드바에 Gemini API Key를 입력하거나 Streamlit Secrets에 등록해 주세요.")
        else:
            with st.spinner(f"Gemini ({prompt_version})가 합성 경로와 실험 리스크를 분석 중입니다..."):
                try:
                    guide_text = generate_synthesis_guide(api_key, selected_row, prompt_version)
                    st.markdown(guide_text)
                except Exception as e:
                    st.error(f"Gemini API 호출 중 오류가 발생했습니다: {e}")
