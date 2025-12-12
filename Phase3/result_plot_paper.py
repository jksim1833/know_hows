import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────────────────────
# 1. IEEE 스타일 설정 (Global Configuration)
# ─────────────────────────────────────────────────────────────
def set_ieee_style():
    # 폰트 설정: Times New Roman
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    
    # 폰트 크기 설정 (논문 컬럼 폭에 맞춤)
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    
    # 라인 및 스타일 설정
    plt.rcParams['axes.linewidth'] = 1.0  # 축 두께
    plt.rcParams['grid.linewidth'] = 0.5  # 그리드 두께
    plt.rcParams['grid.linestyle'] = '--' # 그리드 스타일
    plt.rcParams['grid.alpha'] = 0.5      # 그리드 투명도
    
    # PDF 저장을 위한 설정 (텍스트를 path가 아닌 폰트로 저장)
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

# ─────────────────────────────────────────────────────────────
# 2. 데이터 로드 및 전처리 (통합 구조로 변경)
# ─────────────────────────────────────────────────────────────
def load_and_process_data(csv_file):
    if not os.path.exists(csv_file):
        print(f"[Error] File not found: {csv_file}")
        return None

    df = pd.read_csv(csv_file)
    data_clean = df[df['Status'] == 'Success'].copy()
    
    if data_clean.empty:
        return None

    # 데이터 구조 변경 (Long Format for Combined Plot)
    # Metric 컬럼을 추가하여 G-Eval과 METEOR를 한번에 그리기 위함
    
    # 1. G-Eval 데이터
    df_g = data_clean[['Baseline_G_Eval', 'Proposed_G_Eval']].melt(
        var_name='Model', value_name='Score'
    )
    df_g['Metric'] = 'G-Eval'
    df_g['Model'] = df_g['Model'].replace({
        'Baseline_G_Eval': 'Baseline',
        'Proposed_G_Eval': 'Proposed'
    })

    # 2. METEOR 데이터
    df_m = data_clean[['Baseline_METEOR', 'Proposed_METEOR']].melt(
        var_name='Model', value_name='Score'
    )
    df_m['Metric'] = 'METEOR'
    df_m['Model'] = df_m['Model'].replace({
        'Baseline_METEOR': 'Baseline',
        'Proposed_METEOR': 'Proposed'
    })

    # 3. 통합
    combined_df = pd.concat([df_g, df_m], ignore_index=True)
    return combined_df

# ─────────────────────────────────────────────────────────────
# 3. 차트 그리기 (Box Plot & Bar Plot)
# ─────────────────────────────────────────────────────────────
def plot_ieee_charts(df):
    
    # 흑백 친화적 스타일: 흰색 배경, 검은색 테두리
    # Palette는 boxplot 초기화용이며, 실제 색상은 아래 loop에서 덮어씌웁니다.
    palette = ["#FFFFFF", "#808080"] 
    
    # ─────────────────────────────────────────────────────
    # Figure 1: Box Plot (분포 비교)
    # ─────────────────────────────────────────────────────
    fig1, ax1 = plt.subplots(figsize=(8, 5)) # IEEE 표준 2단 컬럼 폭 고려
    
    sns.boxplot(
        data=df, x='Metric', y='Score', hue='Model',
        palette=palette,
        width=0.5,
        linewidth=1.2, # 선 두께
        fliersize=2,   # 이상치 점 크기
        ax=ax1
    )
    
    # [수정됨] Box Plot 스타일 강제 적용
    # Boxplot은 x축 그룹 순서대로(Metric별) 내부에서 hue 순서대로(Baseline, Proposed) 그려집니다.
    # 즉, 인덱스 0: G-Eval Baseline, 1: G-Eval Proposed, 2: METEOR Baseline, 3: METEOR Proposed
    
    for i, artist in enumerate(ax1.artists):
        artist.set_edgecolor('black') # 테두리 검정
        artist.set_linewidth(1.0)
        
        # 짝수 인덱스 (0, 2...): Baseline -> 흰색 배경 + 빗금
        if i % 2 == 0:
            artist.set_facecolor('white')
            artist.set_hatch('///')
        # 홀수 인덱스 (1, 3...): Proposed -> 회색 배경 + 민무늬
        else:
            artist.set_facecolor('#808080') # 짙은 회색
            artist.set_hatch(None)
            
    # 디자인 다듬기
    ax1.set_title('Distribution of Performance Scores', fontweight='bold', pad=15)
    ax1.set_xlabel('')
    ax1.set_ylabel('Score')
    ax1.grid(True, axis='y', linestyle='--', alpha=0.5)
    ax1.set_axisbelow(True) # 그리드가 박스 뒤로 가게
    
    # 범례 커스터마이징 (Bar Chart와 동일하게)
    legend_handles = [
        mpatches.Patch(facecolor='white', edgecolor='black', hatch='///', label='Baseline'),
        mpatches.Patch(facecolor='#808080', edgecolor='black', label='Proposed')
    ]
    ax1.legend(handles=legend_handles, loc='upper left', frameon=True, framealpha=1, edgecolor='black')

    plt.tight_layout()
    plt.savefig('ieee_boxplot.pdf', format='pdf', dpi=300) 
    plt.savefig('ieee_boxplot.png', format='png', dpi=600) 
    print("✅ Box Plot Saved (PDF/PNG)")

    # ─────────────────────────────────────────────────────
    # Figure 2: Bar Plot (평균 비교 + Error Bar)
    # ─────────────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    
    sns.barplot(
        data=df, x='Metric', y='Score', hue='Model',
        palette=palette,
        edgecolor='black', # 바 테두리 검정
        capsize=0.1,       # 에러바 캡 크기
        err_kws={'linewidth': 1.2, 'color': 'black'}, 
        ax=ax2
    )

    # [수정됨] Bar Chart 해칭 적용 로직
    # Seaborn barplot은 hue 그룹별로 patch를 그리는 경향이 있습니다.
    # (Baseline 막대들 먼저 -> Proposed 막대들 나중)
    
    num_metrics = df['Metric'].nunique() # 2 (G-Eval, METEOR)
    
    for i, bar in enumerate(ax2.patches):
        # 전체 막대 중 앞쪽 절반은 Baseline, 뒤쪽 절반은 Proposed라고 가정 (일반적인 Seaborn 동작)
        # 더 정확히는 i < num_metrics 가 첫 번째 hue 그룹(Baseline)
        
        if i < num_metrics: # Baseline 그룹
            bar.set_hatch('///')
            bar.set_facecolor('white')
            bar.set_edgecolor('black')
        else: # Proposed 그룹
            bar.set_facecolor('#808080') # 회색
            bar.set_hatch(None)
            bar.set_edgecolor('black')

    ax2.set_title('Comparison of Average Scores', fontweight='bold', pad=15)
    ax2.set_xlabel('')
    ax2.set_ylabel('Mean Score')
    ax2.set_ylim(0, 1.1) 
    ax2.grid(True, axis='y', linestyle='--', alpha=0.5)
    ax2.set_axisbelow(True)

    # 범례 (위와 동일)
    ax2.legend(handles=legend_handles, loc='upper left', frameon=True, framealpha=1, edgecolor='black')

    plt.tight_layout()
    plt.savefig('ieee_barplot.pdf', format='pdf', dpi=300)
    plt.savefig('ieee_barplot.png', format='png', dpi=600)
    print("✅ Bar Plot Saved (PDF/PNG)")
    
    plt.show()

# ─────────────────────────────────────────────────────────────
# 실행 부
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    CSV_FILENAME = "experiment_results_20251130_073631.csv"
    
    set_ieee_style()
    df_combined = load_and_process_data(CSV_FILENAME)
    
    if df_combined is not None:
        plot_ieee_charts(df_combined)