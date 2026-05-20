"""
=============================================================
PROJECT 2: CUSTOMER LIFETIME VALUE (LTV) PREDICTION MODEL
=============================================================
Internship Project | Data Analyst Domain | Elevate Labs
Dataset : Online Retail (UCI / Kaggle style)
Tools   : Python, Pandas, XGBoost, Sklearn, Matplotlib, Seaborn
=============================================================
"""

# ──────────────────────────────────────────────
# STEP 0 | IMPORTS
# ──────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings, os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings('ignore')

# Output folder
os.makedirs('/home/claude/outputs', exist_ok=True)

PALETTE   = ['#4F46E5','#7C3AED','#EC4899','#F59E0B','#10B981']
sns.set_theme(style='whitegrid', palette=PALETTE)
plt.rcParams.update({'figure.dpi': 130, 'axes.titlesize': 13, 'axes.labelsize': 11})

print("="*60)
print("  CUSTOMER LIFETIME VALUE PREDICTION MODEL")
print("="*60)

# ──────────────────────────────────────────────
# STEP 1 | LOAD & EXPLORE DATA
# ──────────────────────────────────────────────
print("\n[STEP 1] Loading dataset...")
df = pd.read_csv('/home/claude/online_retail.csv', parse_dates=['InvoiceDate'])
print(f"  Shape     : {df.shape}")
print(f"  Columns   : {list(df.columns)}")
print(f"  Date range: {df['InvoiceDate'].min().date()} → {df['InvoiceDate'].max().date()}")
print(f"  Missing   :\n{df.isnull().sum()}")

# ──────────────────────────────────────────────
# STEP 2 | DATA CLEANING
# ──────────────────────────────────────────────
print("\n[STEP 2] Cleaning data...")
raw_rows = len(df)

# Remove rows with missing CustomerID
df.dropna(subset=['CustomerID'], inplace=True)

# Remove cancellations (InvoiceNo starts with 'C')
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]

# Remove rows with zero or negative quantity / price
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

# Create revenue column
df['Revenue'] = df['Quantity'] * df['UnitPrice']

print(f"  Rows before cleaning : {raw_rows:,}")
print(f"  Rows after  cleaning : {len(df):,}")
print(f"  Unique customers     : {df['CustomerID'].nunique():,}")

# ──────────────────────────────────────────────
# STEP 3 | FEATURE ENGINEERING — RFM + extras
# ──────────────────────────────────────────────
print("\n[STEP 3] Feature engineering (RFM + extras)...")

snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg(
    Recency    = ('InvoiceDate', lambda x: (snapshot_date - x.max()).days),
    Frequency  = ('InvoiceNo',   'nunique'),
    Monetary   = ('Revenue',     'sum'),
    AvgOrderValue  = ('Revenue', 'mean'),
    TotalItems     = ('Quantity', 'sum'),
    UniqueProducts = ('Description', 'nunique'),
    AvgQuantity    = ('Quantity', 'mean'),
    CustomerSpan   = ('InvoiceDate', lambda x: (x.max() - x.min()).days),
).reset_index()

# LTV target: total revenue per customer (log-transformed for modelling)
rfm['LTV']     = rfm['Monetary']
rfm['LTV_log'] = np.log1p(rfm['LTV'])

# Derived ratios
rfm['RevenuePerVisit'] = rfm['Monetary'] / rfm['Frequency']
rfm['ItemsPerVisit']   = rfm['TotalItems'] / rfm['Frequency']
rfm['ActiveDaysRatio'] = rfm['CustomerSpan'] / (rfm['CustomerSpan'].max() + 1)

print(f"  RFM table shape : {rfm.shape}")
print(rfm.describe().round(2).to_string())

# ──────────────────────────────────────────────
# STEP 4 | EXPLORATORY DATA ANALYSIS (EDA)
# ──────────────────────────────────────────────
print("\n[STEP 4] Running EDA & saving plots...")

# — Fig 1: Distribution plots of RFM
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('RFM Feature Distributions', fontsize=15, fontweight='bold')
for ax, col, color in zip(axes, ['Recency','Frequency','Monetary'], PALETTE[:3]):
    data = rfm[col].clip(upper=rfm[col].quantile(0.99))
    ax.hist(data, bins=40, color=color, edgecolor='white', alpha=0.85)
    ax.set_title(col); ax.set_xlabel('Value'); ax.set_ylabel('Count')
plt.tight_layout()
plt.savefig('/home/claude/outputs/01_rfm_distributions.png', bbox_inches='tight')
plt.close()
print("  Saved: 01_rfm_distributions.png")

# — Fig 2: Top 10 countries by revenue
country_rev = (
    df.groupby('Country')['Revenue'].sum()
      .sort_values(ascending=False)
      .head(10)
)
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(country_rev.index[::-1], country_rev.values[::-1],
               color=sns.color_palette(PALETTE*2, 10))
ax.set_title('Top 10 Countries by Total Revenue', fontweight='bold')
ax.set_xlabel('Total Revenue (£)')
for bar, val in zip(bars, country_rev.values[::-1]):
    ax.text(bar.get_width()*1.005, bar.get_y()+bar.get_height()/2,
            f'£{val:,.0f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('/home/claude/outputs/02_revenue_by_country.png', bbox_inches='tight')
plt.close()
print("  Saved: 02_revenue_by_country.png")

# — Fig 3: Monthly revenue trend
df['YearMonth'] = df['InvoiceDate'].dt.to_period('M')
monthly = df.groupby('YearMonth')['Revenue'].sum().reset_index()
monthly['YearMonth_str'] = monthly['YearMonth'].astype(str)
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(monthly['YearMonth_str'], monthly['Revenue'], marker='o',
        color=PALETTE[0], linewidth=2, markersize=5)
ax.fill_between(monthly['YearMonth_str'], monthly['Revenue'],
                alpha=0.15, color=PALETTE[0])
ax.set_title('Monthly Revenue Trend', fontweight='bold')
ax.set_xlabel('Month'); ax.set_ylabel('Revenue (£)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('/home/claude/outputs/03_monthly_revenue_trend.png', bbox_inches='tight')
plt.close()
print("  Saved: 03_monthly_revenue_trend.png")

# — Fig 4: Correlation heatmap
feat_cols = ['Recency','Frequency','Monetary','AvgOrderValue',
             'TotalItems','UniqueProducts','CustomerSpan','LTV']
corr = rfm[feat_cols].corr()
fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, ax=ax, linewidths=0.5)
ax.set_title('Feature Correlation Matrix', fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/outputs/04_correlation_matrix.png', bbox_inches='tight')
plt.close()
print("  Saved: 04_correlation_matrix.png")

# — Fig 5: LTV distribution (raw vs log)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.hist(rfm['LTV'].clip(upper=rfm['LTV'].quantile(0.95)), bins=50,
         color=PALETTE[2], edgecolor='white')
ax1.set_title('LTV Distribution (Raw)'); ax1.set_xlabel('LTV (£)')
ax2.hist(rfm['LTV_log'], bins=50, color=PALETTE[3], edgecolor='white')
ax2.set_title('LTV Distribution (Log-transformed)'); ax2.set_xlabel('log(LTV+1)')
plt.tight_layout()
plt.savefig('/home/claude/outputs/05_ltv_distribution.png', bbox_inches='tight')
plt.close()
print("  Saved: 05_ltv_distribution.png")

# ──────────────────────────────────────────────
# STEP 5 | MODEL TRAINING
# ──────────────────────────────────────────────
print("\n[STEP 5] Training models...")

FEATURES = ['Recency','Frequency','AvgOrderValue','TotalItems',
            'UniqueProducts','AvgQuantity','CustomerSpan',
            'RevenuePerVisit','ItemsPerVisit','ActiveDaysRatio']
TARGET   = 'LTV_log'

X = rfm[FEATURES]
y = rfm[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler  = StandardScaler()
Xs_train = scaler.fit_transform(X_train)
Xs_test  = scaler.transform(X_test)

models = {
    'Ridge Regression'         : Ridge(alpha=1.0),
    'Random Forest'            : RandomForestRegressor(n_estimators=150, max_depth=8,
                                                        random_state=42, n_jobs=-1),
    'Gradient Boosting'        : GradientBoostingRegressor(n_estimators=150,
                                                            learning_rate=0.08,
                                                            max_depth=4, random_state=42),
    'XGBoost'                  : XGBRegressor(n_estimators=200, learning_rate=0.07,
                                              max_depth=5, subsample=0.8,
                                              colsample_bytree=0.8, random_state=42,
                                              verbosity=0),
}

results = {}
for name, model in models.items():
    if name == 'Ridge Regression':
        model.fit(Xs_train, y_train)
        preds = model.predict(Xs_test)
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)
    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'preds': preds}
    print(f"  {name:<25} MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")

# Best model by R2
best_name = max(results, key=lambda k: results[k]['R2'])
best_preds = results[best_name]['preds']
print(f"\n  ✅ Best model: {best_name}  (R²={results[best_name]['R2']:.4f})")

# ──────────────────────────────────────────────
# STEP 6 | VISUALIZE MODEL RESULTS
# ──────────────────────────────────────────────
print("\n[STEP 6] Generating model evaluation plots...")

# — Fig 6: Model comparison bar chart
metrics_df = pd.DataFrame(results).T.drop(columns='preds').astype(float)
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle('Model Performance Comparison', fontweight='bold', fontsize=14)
for ax, metric, ascending in zip(axes, ['MAE','RMSE','R2'], [True, True, False]):
    vals = metrics_df[metric].sort_values(ascending=ascending)
    colors = [PALETTE[0] if i == 0 else '#CBD5E1' for i in range(len(vals))]
    ax.barh(vals.index, vals.values, color=colors, edgecolor='white')
    ax.set_title(metric); ax.set_xlabel(metric)
    for i, (idx, val) in enumerate(vals.items()):
        ax.text(val * 1.01, i, f'{val:.3f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('/home/claude/outputs/06_model_comparison.png', bbox_inches='tight')
plt.close()
print("  Saved: 06_model_comparison.png")

# — Fig 7: Actual vs Predicted (best model)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ax1.scatter(y_test, best_preds, alpha=0.4, color=PALETTE[0], s=18, edgecolors='none')
lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
ax1.plot(lims, lims, 'r--', linewidth=1.5, label='Perfect fit')
ax1.set_title(f'Actual vs Predicted — {best_name}', fontweight='bold')
ax1.set_xlabel('Actual log(LTV)'); ax1.set_ylabel('Predicted log(LTV)')
ax1.legend()
residuals = y_test.values - best_preds
ax2.hist(residuals, bins=40, color=PALETTE[2], edgecolor='white', alpha=0.85)
ax2.axvline(0, color='red', linestyle='--', linewidth=1.5)
ax2.set_title('Residual Distribution', fontweight='bold')
ax2.set_xlabel('Residual'); ax2.set_ylabel('Count')
plt.tight_layout()
plt.savefig('/home/claude/outputs/07_actual_vs_predicted.png', bbox_inches='tight')
plt.close()
print("  Saved: 07_actual_vs_predicted.png")

# — Fig 8: Feature importance (best non-Ridge model)
best_tree = [m for n, m in models.items() if n != 'Ridge Regression' and n == best_name]
if not best_tree:  # fallback to XGBoost
    best_tree = [models['XGBoost']]
feat_imp = pd.Series(best_tree[0].feature_importances_, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(9, 6))
colors = sns.color_palette(PALETTE*3, len(FEATURES))
ax.barh(feat_imp.index, feat_imp.values, color=colors, edgecolor='white')
ax.set_title(f'Feature Importance — {best_name}', fontweight='bold')
ax.set_xlabel('Importance Score')
plt.tight_layout()
plt.savefig('/home/claude/outputs/08_feature_importance.png', bbox_inches='tight')
plt.close()
print("  Saved: 08_feature_importance.png")

# ──────────────────────────────────────────────
# STEP 7 | CUSTOMER SEGMENTATION BY LTV
# ──────────────────────────────────────────────
print("\n[STEP 7] Customer segmentation by predicted LTV...")

# Predict LTV for all customers using XGBoost
xgb_model = models['XGBoost']
rfm['Predicted_LTV_log'] = xgb_model.predict(rfm[FEATURES])
rfm['Predicted_LTV']     = np.expm1(rfm['Predicted_LTV_log'])

# Segment
q33 = rfm['Predicted_LTV'].quantile(0.33)
q66 = rfm['Predicted_LTV'].quantile(0.66)
def segment(val):
    if val >= q66:   return 'High Value 🏆'
    elif val >= q33: return 'Mid Value 💼'
    else:            return 'Low Value 🌱'

rfm['Segment'] = rfm['Predicted_LTV'].apply(segment)
seg_counts = rfm['Segment'].value_counts()
print(f"\n  Segment distribution:\n{seg_counts.to_string()}")

# — Fig 9: Segment pie + box plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
colors_seg = [PALETTE[0], PALETTE[2], PALETTE[4]]
ax1.pie(seg_counts.values, labels=seg_counts.index,
        colors=colors_seg, autopct='%1.1f%%',
        startangle=140, pctdistance=0.8,
        wedgeprops={'edgecolor':'white','linewidth':2})
ax1.set_title('Customer Segments by Predicted LTV', fontweight='bold')

order = ['Low Value 🌱', 'Mid Value 💼', 'High Value 🏆']
seg_data = [rfm[rfm['Segment']==s]['Predicted_LTV'].clip(
              upper=rfm['Predicted_LTV'].quantile(0.97)) for s in order]
bp = ax2.boxplot(seg_data, labels=['Low','Mid','High'],
                 patch_artist=True, notch=False)
for patch, color in zip(bp['boxes'], colors_seg[::-1]):
    patch.set_facecolor(color); patch.set_alpha(0.7)
ax2.set_title('Predicted LTV Distribution by Segment', fontweight='bold')
ax2.set_xlabel('Segment'); ax2.set_ylabel('Predicted LTV (£)')
plt.tight_layout()
plt.savefig('/home/claude/outputs/09_customer_segments.png', bbox_inches='tight')
plt.close()
print("  Saved: 09_customer_segments.png")

# — Fig 10: RFM profile per segment
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle('RFM Profile by Customer Segment', fontweight='bold')
for ax, col in zip(axes, ['Recency','Frequency','AvgOrderValue']):
    seg_means = rfm.groupby('Segment')[col].mean().reindex(order)
    ax.bar(seg_means.index, seg_means.values,
           color=colors_seg[::-1], edgecolor='white', width=0.5)
    ax.set_title(col); ax.set_xlabel('Segment'); ax.set_ylabel(f'Avg {col}')
    for i, val in enumerate(seg_means.values):
        ax.text(i, val * 1.01, f'{val:.1f}', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig('/home/claude/outputs/10_rfm_by_segment.png', bbox_inches='tight')
plt.close()
print("  Saved: 10_rfm_by_segment.png")

# ──────────────────────────────────────────────
# STEP 8 | EXPORT FINAL CSV
# ──────────────────────────────────────────────
print("\n[STEP 8] Exporting final LTV prediction CSV...")

final_df = rfm[['CustomerID','Recency','Frequency','Monetary','AvgOrderValue',
                 'UniqueProducts','CustomerSpan','LTV','Predicted_LTV','Segment']].copy()
final_df = final_df.rename(columns={
    'Monetary': 'Actual_LTV',
    'Predicted_LTV': 'Predicted_LTV_GBP'
})
final_df['Predicted_LTV_GBP'] = final_df['Predicted_LTV_GBP'].round(2)
final_df['Actual_LTV']        = final_df['Actual_LTV'].round(2)
final_df.sort_values('Predicted_LTV_GBP', ascending=False, inplace=True)
final_df.to_csv('/home/claude/outputs/ltv_predictions.csv', index=False)
print(f"  Exported {len(final_df):,} rows → outputs/ltv_predictions.csv")
print(f"\n  Top 5 predicted High-Value customers:")
print(final_df[['CustomerID','Actual_LTV','Predicted_LTV_GBP','Segment']].head().to_string(index=False))

# ──────────────────────────────────────────────
# STEP 9 | FINAL SUMMARY DASHBOARD IMAGE
# ──────────────────────────────────────────────
print("\n[STEP 9] Creating summary dashboard image...")

fig = plt.figure(figsize=(18, 12))
fig.patch.set_facecolor('#0F172A')
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35)

title_kw = dict(fontsize=10, fontweight='bold', color='white', pad=8)
val_color = '#A5F3FC'

def dark_ax(ax):
    ax.set_facecolor('#1E293B')
    ax.tick_params(colors='#94A3B8', labelsize=8)
    ax.xaxis.label.set_color('#94A3B8')
    ax.yaxis.label.set_color('#94A3B8')
    for spine in ax.spines.values():
        spine.set_edgecolor('#334155')
    return ax

# KPI Cards (row 0, col 0-3)
kpi_data = [
    ('Total Customers', f"{rfm.shape[0]:,}",           PALETTE[0]),
    ('Total Revenue',   f"£{rfm['LTV'].sum():,.0f}",   PALETTE[1]),
    ('Avg LTV',         f"£{rfm['LTV'].mean():,.0f}",  PALETTE[2]),
    ('Best Model R²',   f"{results[best_name]['R2']:.3f}", PALETTE[3]),
]
for i, (label, value, color) in enumerate(kpi_data):
    ax = fig.add_subplot(gs[0, i])
    ax.set_facecolor(color)
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    ax.axis('off')
    ax.text(0.5, 0.62, value, ha='center', va='center',
            fontsize=20, fontweight='bold', color='white', transform=ax.transAxes)
    ax.text(0.5, 0.28, label, ha='center', va='center',
            fontsize=10, color='white', alpha=0.85, transform=ax.transAxes)

# Monthly revenue (row 1, col 0-1)
ax1 = dark_ax(fig.add_subplot(gs[1, 0:2]))
ax1.plot(monthly['YearMonth_str'], monthly['Revenue'],
         color=val_color, linewidth=2, marker='o', markersize=4)
ax1.fill_between(range(len(monthly)), monthly['Revenue'], alpha=0.2, color=val_color)
ax1.set_xticks(range(len(monthly)))
ax1.set_xticklabels(monthly['YearMonth_str'], rotation=45, fontsize=7)
ax1.set_title('Monthly Revenue Trend', **title_kw)

# Segment pie (row 1, col 2)
ax2 = fig.add_subplot(gs[1, 2])
ax2.set_facecolor('#1E293B')
wedges, texts, autotexts = ax2.pie(
    seg_counts.values, labels=seg_counts.index,
    colors=colors_seg, autopct='%1.0f%%', startangle=90,
    wedgeprops={'edgecolor':'#0F172A','linewidth':2},
    textprops={'color':'white','fontsize':8})
for at in autotexts:
    at.set_fontsize(9); at.set_fontweight('bold')
ax2.set_title('Customer Segments', **title_kw)

# Feature importance (row 1, col 3)
ax3 = dark_ax(fig.add_subplot(gs[1, 3]))
fi_top = feat_imp.tail(6)
bars = ax3.barh(fi_top.index, fi_top.values,
                color=sns.color_palette(PALETTE, 6), edgecolor='none')
ax3.set_title('Top Feature Importance', **title_kw)

# Actual vs Predicted (row 2, col 0-1)
ax4 = dark_ax(fig.add_subplot(gs[2, 0:2]))
ax4.scatter(y_test, best_preds, alpha=0.35, color=PALETTE[1], s=12, edgecolors='none')
ax4.plot(lims, lims, color='#F87171', linewidth=1.5, linestyle='--')
ax4.set_title(f'Actual vs Predicted LTV ({best_name})', **title_kw)
ax4.set_xlabel('Actual'); ax4.set_ylabel('Predicted')

# Model comparison (row 2, col 2-3)
ax5 = dark_ax(fig.add_subplot(gs[2, 2:4]))
model_names = list(metrics_df.index)
r2_vals     = metrics_df['R2'].values
bar_colors  = [PALETTE[0] if n == best_name else '#334155' for n in model_names]
bars = ax5.barh(model_names, r2_vals, color=bar_colors, edgecolor='none')
ax5.set_title('Model R² Comparison', **title_kw)
ax5.set_xlabel('R² Score')
ax5.set_xlim(0, 1)
for bar, val in zip(bars, r2_vals):
    ax5.text(val + 0.01, bar.get_y()+bar.get_height()/2,
             f'{val:.3f}', va='center', fontsize=9, color='white')

fig.text(0.5, 0.97, 'CUSTOMER LIFETIME VALUE — ANALYSIS DASHBOARD',
         ha='center', fontsize=16, fontweight='bold', color='white')
fig.text(0.5, 0.94, 'Internship Project | Data Analyst | Elevate Labs',
         ha='center', fontsize=10, color='#94A3B8')

plt.savefig('/home/claude/outputs/00_main_dashboard.png',
            bbox_inches='tight', facecolor='#0F172A', dpi=140)
plt.close()
print("  Saved: 00_main_dashboard.png")

# ──────────────────────────────────────────────
# FINAL SUMMARY
# ──────────────────────────────────────────────
print("\n" + "="*60)
print("  PROJECT COMPLETE — SUMMARY")
print("="*60)
print(f"  Dataset rows (clean)  : {len(df):,}")
print(f"  Unique customers      : {rfm.shape[0]:,}")
print(f"  Features engineered   : {len(FEATURES)}")
print(f"  Models trained        : {len(models)}")
print(f"  Best model            : {best_name}")
print(f"    MAE  = {results[best_name]['MAE']:.4f}")
print(f"    RMSE = {results[best_name]['RMSE']:.4f}")
print(f"    R²   = {results[best_name]['R2']:.4f}")
print(f"\n  Customer segments:")
for seg, cnt in seg_counts.items():
    pct = cnt/rfm.shape[0]*100
    print(f"    {seg:<25} : {cnt:,} ({pct:.1f}%)")
print(f"\n  Output files in /home/claude/outputs/")
print("="*60)
