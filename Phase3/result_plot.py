import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm
import os
import platform

# ─────────────────────────────────────────────────────────────
# 1. 폰트 및 스타일 설정 (진중한 명조체/Serif 스타일)
# ─────────────────────────────────────────────────────────────
def set_style_and_font():
    # 그래프 기본 스타일을 'whitegrid'로 설정 (깔끔한 논문 스타일)
    sns.set_style("whitegrid")
    
    # OS별 명조체(Serif) 자동 설정
    system_name = platform.system()
    
    if system_name == "Windows":
        # Windows: 바탕(Batang) - Times New Roman과 가장 유사한 한글 폰트
        font_name = "Batang" 
    elif system_name == "Darwin": # Mac
        # Mac: 애플명조(AppleMyungjo)
        font_name = "AppleMyungjo"
    else:
        # Linux: 나눔명조 (설치되어 있다고 가정)
        font_name = "NanumMyeongjo"

    try:
        plt.rc('font', family=font_name)
        plt.rc('axes', unicode_minus=False) # 마이너스 기호 깨짐 방지
        print(f"[Info] 폰트 설정 완료: {font_name} (Serif/명조 스타일)")
    except Exception as e:
        print(f"[Warning] 폰트 설정 실패: {e}. 기본 폰트로 진행합니다.")

# ─────────────────────────────────────────────────────────────
# 2. 데이터 로드 및 전처리
# ─────────────────────────────────────────────────────────────
def load_and_process_data(csv_file):
    if not os.path.exists(csv_file):
        print(f"[Error] 파일이 없습니다: {csv_file}")
        return None, None

    df = pd.read_csv(csv_file)
    data_clean = df[df['Status'] == 'Success'].copy()
    
    if data_clean.empty:
        print("[Error] 성공한 데이터가 없습니다.")
        return None, None

    # G-Eval 전처리
    g_eval_df = data_clean[['Baseline_G_Eval', 'Proposed_G_Eval']].melt(var_name='Model', value_name='Score')
    g_eval_df['Model'] = g_eval_df['Model'].replace({
        'Baseline_G_Eval': 'Gemini 2.5-flash',
        'Proposed_G_Eval': 'Know-hows heritage'
    })
    
    # METEOR 전처리
    meteor_df = data_clean[['Baseline_METEOR', 'Proposed_METEOR']].melt(var_name='Model', value_name='Score')
    meteor_df['Model'] = meteor_df['Model'].replace({
        'Baseline_METEOR': 'Gemini 2.5-flash',
        'Proposed_METEOR': 'Know-hows heritage'
    })
    
    return g_eval_df, meteor_df

# ─────────────────────────────────────────────────────────────
# 3. 그래프 그리기 함수 (업데이트된 문법 적용)
# ─────────────────────────────────────────────────────────────
def plot_charts(g_eval_df, meteor_df):
    # 색상 팔레트 설정 (진중한 톤)
    custom_palette = "muted" # or "deep"

    # --- 그림 1: 분포 (Box Plot) ---
    fig1, axes1 = plt.subplots(1, 2, figsize=(12, 6))

    # G-Eval Box Plot
    sns.boxplot(
        data=g_eval_df, x='Model', y='Score', hue='Model', 
        ax=axes1[0], palette=custom_palette, legend=False
    )
    axes1[0].set_title('G-Eval Score Distribution', fontsize=14, fontweight='bold')
    axes1[0].set_xlabel('')
    axes1[0].set_ylabel('Score', fontsize=12)

    # METEOR Box Plot
    sns.boxplot(
        data=meteor_df, x='Model', y='Score', hue='Model', 
        ax=axes1[1], palette=custom_palette, legend=False
    )
    axes1[1].set_title('METEOR Score Distribution', fontsize=14, fontweight='bold')
    axes1[1].set_xlabel('')
    axes1[1].set_ylabel('Score', fontsize=12)

    plt.tight_layout()
    plt.savefig('distribution_comparison_e3000.png', dpi=330)
    print("✅ [Output] distribution_comparison.png 저장됨")

    # --- 그림 2: 평균 (Bar Plot) ---
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 6))

    # G-Eval Bar Plot
    sns.barplot(
        data=g_eval_df, x='Model', y='Score', hue='Model',
        ax=axes2[0], palette=custom_palette, errorbar=None, legend=False
    )
    axes2[0].set_title('Average G-Eval Score', fontsize=14, fontweight='bold')
    axes2[0].set_ylabel('Mean Score', fontsize=12)
    axes2[0].set_xlabel('')
    
    # 값 표시 (Annotation)
    #for container in axes2[0].containers:
    #    axes2[0].bar_label(container, fmt='%.3f', padding=3, fontsize=11)

    # METEOR Bar Plot
    sns.barplot(
        data=meteor_df, x='Model', y='Score', hue='Model',
        ax=axes2[1], palette=custom_palette, errorbar=None, legend=False
    )
    axes2[1].set_title('Average METEOR Score', fontsize=14, fontweight='bold')
    axes2[1].set_ylabel('Mean Score', fontsize=12)
    axes2[1].set_xlabel('')

    # 값 표시 (Annotation)
    #for container in axes2[1].containers:
        #axes2[1].bar_label(container, fmt='%.3f', padding=3, fontsize=11)

    plt.tight_layout()
    plt.savefig('average_comparison_e3000.png', dpi=330)
    print("✅ [Output] average_comparison.png 저장됨")
    
    plt.show()

# ─────────────────────────────────────────────────────────────
# 실행 부
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 파일명은 사용자 환경에 맞게 확인하세요
    CSV_FILENAME = "experiment_results_20251130_073631.csv"
    
    set_style_and_font()
    g_data, m_data = load_and_process_data(CSV_FILENAME)
    
    if g_data is not None:
        plot_charts(g_data, m_data)