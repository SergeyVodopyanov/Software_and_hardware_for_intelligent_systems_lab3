import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr, linregress

path_2025 = r'C:\Users\vodop\OneDrive\Магистратура\Программно-аппаратные средства интеллектуальных систем\Датасеты\TOP500_202511.xlsx'
path_2020 = r'C:\Users\vodop\OneDrive\Магистратура\Программно-аппаратные средства интеллектуальных систем\Датасеты\TOP500_202011.xlsx'

df_2025_raw = pd.read_excel(path_2025)
df_2020_raw = pd.read_excel(path_2020)

def find_col(df, keywords):
    for col in df.columns:
        col_str = str(col).lower()
        for k in keywords:
            if k.lower() in col_str:
                return col
    return None

def prepare_df(df, rpeak_col, hpcg_col):
    if rpeak_col is None or hpcg_col is None:
        return pd.DataFrame()
    
    df_clean = df[[rpeak_col, hpcg_col]].copy()
    df_clean.columns = ['Rpeak', 'HPCG']
    
    for col in df_clean.columns:
        df_clean[col] = pd.to_numeric(
            df_clean[col].astype(str).str.replace(',', '.'), 
            errors='coerce'
        )
    
    df_clean.dropna(inplace=True)
    df_clean = df_clean[(df_clean['Rpeak'] > 0) & (df_clean['HPCG'] > 0)]
    return df_clean

rpeak_2025 = find_col(df_2025_raw, ['Rpeak', 'Peak', 'Rmax'])
hpcg_2025 = find_col(df_2025_raw, ['HPCG'])
rpeak_2020 = find_col(df_2020_raw, ['Rpeak', 'Peak', 'Rmax'])
hpcg_2020 = find_col(df_2020_raw, ['HPCG'])

df_2025 = prepare_df(df_2025_raw, rpeak_2025, hpcg_2025)
df_2020 = prepare_df(df_2020_raw, rpeak_2020, hpcg_2020)

def make_plot(df, year_label, ax):
    if len(df) < 2:
        return None, None, None, None
    
    pearson_val, pearson_p = pearsonr(df['Rpeak'], df['HPCG'])
    spearman_val, spearman_p = spearmanr(df['Rpeak'], df['HPCG'])
    
    ax.scatter(df['Rpeak'], df['HPCG'], alpha=0.6, s=40, edgecolors='k', linewidth=0.5)
    
    if len(df) > 1:
        slope, intercept, r_value, p_val, std_err = linregress(
            np.log10(df['Rpeak']), 
            np.log10(df['HPCG'])
        )
        x_fit = np.logspace(
            np.log10(df['Rpeak'].min()), 
            np.log10(df['Rpeak'].max()), 
            100
        )
        y_fit = 10**(intercept + slope * np.log10(x_fit))
        
        ax.plot(x_fit, y_fit, 'r-', linewidth=2.5)
    
    ax.set_title(f'{year_label} (n={len(df)})')
    ax.set_xlabel('Rpeak [TFlop/s]')
    ax.set_ylabel('HPCG [TFlop/s]')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, which="both", ls="--", alpha=0.3)
    
    return pearson_val, pearson_p, spearman_val, spearman_p

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

pearson_2025, p_pearson_2025, spearman_2025, p_spearman_2025 = make_plot(df_2025, '2025', ax1)
pearson_2020, p_pearson_2020, spearman_2020, p_spearman_2020 = make_plot(df_2020, '2020', ax2)

plt.tight_layout()
plt.show()

data_results = []

if pearson_2025 is not None:
    data_results.append({
        'Год': '2025',
        'Пирсон': f'{pearson_2025:.4f}',
        'P Пирсон': f'{p_pearson_2025:.4f}',
        'Спирмен': f'{spearman_2025:.4f}',
        'P Спирмен': f'{p_spearman_2025:.4f}',
        'Систем': len(df_2025),
        'p_raw_pearson': p_pearson_2025,
        'p_raw_spearman': p_spearman_2025,
        'r_pearson': pearson_2025,
        'r_spearman': spearman_2025
    })

if pearson_2020 is not None:
    data_results.append({
        'Год': '2020',
        'Пирсон': f'{pearson_2020:.4f}',
        'P Пирсон': f'{p_pearson_2020:.4f}',
        'Спирмен': f'{spearman_2020:.4f}',
        'P Спирмен': f'{p_spearman_2020:.4f}',
        'Систем': len(df_2020),
        'p_raw_pearson': p_pearson_2020,
        'p_raw_spearman': p_spearman_2020,
        'r_pearson': pearson_2020,
        'r_spearman': spearman_2020
    })

results_df = pd.DataFrame(data_results)

if len(data_results) == 2:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    years = results_df['Год'].tolist()
    pearson_vals = results_df['r_pearson'].tolist()
    spearman_vals = results_df['r_spearman'].tolist()
    
    x_pos = np.arange(len(years))
    width = 0.35
    
    bars1 = ax1.bar(x_pos - width/2, pearson_vals, width, color='skyblue', edgecolor='black')
    bars2 = ax1.bar(x_pos + width/2, spearman_vals, width, color='lightcoral', edgecolor='black')
    
    ax1.set_xlabel('Год')
    ax1.set_ylabel('Корреляция')
    ax1.set_title('Сравнение корреляций')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(years)
    ax1.grid(True, alpha=0.3, axis='y')
    
    pearson_diff = pearson_vals[0] - pearson_vals[1]
    spearman_diff = spearman_vals[0] - spearman_vals[1]
    
    metrics = ['Пирсон', 'Спирмен']
    diff_vals = [pearson_diff, spearman_diff]
    
    ax2.bar(metrics, diff_vals, color=['blue', 'red'], edgecolor='black')
    ax2.set_xlabel('Метод')
    ax2.set_ylabel('Изменение')
    ax2.set_title('Разница 2025-2020')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()
    
    def get_strength(val):
        abs_val = abs(val)
        if abs_val >= 0.9:
            return "очень сильная"
        elif abs_val >= 0.7:
            return "сильная"
        elif abs_val >= 0.5:
            return "средняя"
        elif abs_val >= 0.3:
            return "слабая"
        else:
            return "очень слабая"
    
    fig, ax = plt.subplots(figsize=(8, 4))
    
    corr_data = []
    for i in range(len(years)):
        corr_data.append([pearson_vals[i], spearman_vals[i]])
    
    corr_matrix = np.array(corr_data)
    im = ax.imshow(corr_matrix, cmap='RdYlGn', aspect='auto')
    
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Пирсон', 'Спирмен'])
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels(years)
    ax.set_title('Корреляции')
    
    for i in range(len(years)):
        for j in range(2):
            ax.text(j, i, f'{corr_matrix[i, j]:.3f}', ha="center", va="center", color="black")
    
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()