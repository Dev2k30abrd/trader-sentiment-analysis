"""
Trader Performance vs Market Sentiment
Primetrade.ai — Data Science Intern Assignment
Author: Devansh

HOW TO RUN:
    1. Place fear_greed_index.csv and historical_data.csv in same folder
    2. Open terminal in VS Code (Ctrl+`)
    3. python analyze.py
"""

import os, sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report
from sklearn.cluster import KMeans

FEAR_COLOR    = '#E74C3C'
GREED_COLOR   = '#2ECC71'
NEUTRAL_COLOR = '#3498DB'
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({'figure.dpi':120,'axes.titlesize':13,'axes.labelsize':11})
os.makedirs('charts', exist_ok=True)

def sep(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")

def safe_col(df, col):
    """Return Series even if column name is duplicated (returns DataFrame)."""
    s = df[col]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return s

# ══════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════
sep("PART A — DATA LOADING & PREPARATION")

fg_candidates = [f for f in os.listdir('.') if f.endswith('.csv') and ('fear' in f.lower() or 'greed' in f.lower())]
tr_candidates = [f for f in os.listdir('.') if f.endswith('.csv') and any(k in f.lower() for k in ['trade','historical','hyperliquid'])]

if not fg_candidates: print("ERROR: Fear/Greed CSV not found."); sys.exit(1)
if not tr_candidates: print("ERROR: Trades CSV not found.");     sys.exit(1)

fg_file, tr_file = fg_candidates[0], tr_candidates[0]
print(f"Fear/Greed : {fg_file}")
print(f"Trades     : {tr_file}")

fg     = pd.read_csv(fg_file)
trades = pd.read_csv(tr_file)

fg.columns     = [c.strip().lower() for c in fg.columns]
trades.columns = [c.strip().lower().replace(' ','_') for c in trades.columns]

print(f"\n[Fear/Greed] {len(fg):,} rows x {fg.shape[1]} cols | dupes: {fg.duplicated().sum()}")
print(f"[Trades]     {len(trades):,} rows x {trades.shape[1]} cols | dupes: {trades.duplicated().sum()}")
mv = trades.isnull().sum(); mv = mv[mv>0]
print(f"Missing (trades): {mv.to_dict() if len(mv) else 'none'}")

# ══════════════════════════════════════════════════════════════
# PARSE FEAR/GREED DATES
# ══════════════════════════════════════════════════════════════
date_col_fg = next((c for c in fg.columns if 'date' in c or 'time' in c), fg.columns[0])
sample_fg   = str(fg[date_col_fg].iloc[0]).strip()

try:
    val  = float(sample_fg)
    unit = 's' if val < 1e12 else 'ms'
    fg['date'] = pd.to_datetime(fg[date_col_fg].astype(float), unit=unit, errors='coerce')
except ValueError:
    fg['date'] = pd.to_datetime(fg[date_col_fg], dayfirst=True, errors='coerce')

fg = fg.dropna(subset=['date'])
fg['date'] = fg['date'].dt.normalize()

class_col = next((c for c in fg.columns if any(k in c for k in ['class','sentiment','label'])), None)
val_col   = next((c for c in fg.columns if c == 'value'), None)

if class_col:
    fg = fg.rename(columns={class_col: 'sentiment'})
elif val_col:
    fg['sentiment'] = pd.cut(
        pd.to_numeric(fg[val_col], errors='coerce'),
        bins=[0,25,45,55,75,100],
        labels=['Extreme Fear','Fear','Neutral','Greed','Extreme Greed']
    )
else:
    fg['sentiment'] = 'Unknown'

fg['sentiment_binary'] = fg['sentiment'].apply(
    lambda x: 'Fear' if str(x).strip().lower() in ['fear','extreme fear'] else 'Greed'
)
fg = fg.sort_values('date').drop_duplicates(subset='date')
print(f"\nFear/Greed dates: {fg['date'].min().date()} to {fg['date'].max().date()}")
print(fg[['date','sentiment','sentiment_binary']].tail(3).to_string(index=False))

# ══════════════════════════════════════════════════════════════
# PARSE TRADES DATES
# ══════════════════════════════════════════════════════════════
time_col = next((c for c in trades.columns if 'time' in c), trades.columns[0])
sample_t = str(trades[time_col].iloc[0]).strip()
print(f"\nTime column: '{time_col}' | sample: {sample_t}")

try:
    fv   = float(sample_t.replace(',',''))
    unit = 'ms' if fv > 1e12 else 's'
    trades['date'] = pd.to_datetime(
        trades[time_col].astype(str).str.replace(',','').astype(float), unit=unit, errors='coerce'
    )
except ValueError:
    trades['date'] = pd.to_datetime(trades[time_col], dayfirst=True, errors='coerce')

if hasattr(trades['date'], 'dt') and trades['date'].dt.tz is not None:
    trades['date'] = trades['date'].dt.tz_localize(None)
trades['date'] = trades['date'].dt.normalize()
trades = trades.dropna(subset=['date'])
print(f"Trades dates: {trades['date'].min().date()} to {trades['date'].max().date()}")

# ══════════════════════════════════════════════════════════════
# STANDARDISE COLUMNS — one target per source column only
# ══════════════════════════════════════════════════════════════
used = set()
rename = {}
for c in trades.columns:
    cl = c.lower()
    if any(k in cl for k in ['pnl','closed_pnl','closedpnl','realized']) and 'closedpnl' not in used:
        rename[c] = 'closedpnl'; used.add('closedpnl')
    elif any(k in cl for k in ['account','trader','user','wallet','address']) and 'account' not in used:
        rename[c] = 'account'; used.add('account')
    elif cl == 'side' and 'side' not in used:
        rename[c] = 'side'; used.add('side')
    elif 'leverage' in cl and 'leverage' not in used:
        rename[c] = 'leverage'; used.add('leverage')
    elif cl in ('size','quantity','notional') and 'usd' not in cl and 'size' not in used:
        rename[c] = 'size'; used.add('size')

trades = trades.rename(columns=rename)
print(f"\nRenamed: {rename}")

for col in ['closedpnl','leverage','size']:
    if col in trades.columns:
        trades[col] = pd.to_numeric(safe_col(trades, col), errors='coerce')

trades = trades.dropna(subset=['account'])
print(f"Clean trades: {len(trades):,} rows | {trades['account'].nunique():,} traders")

# ══════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════
trades['is_win'] = (pd.to_numeric(safe_col(trades,'closedpnl'), errors='coerce') > 0).astype(int) \
                    if 'closedpnl' in trades.columns else 0

# Long/short from 'side' (already deduplicated above)
if 'side' in trades.columns:
    s = safe_col(trades,'side').astype(str).str.strip().str.lower()
    trades['is_long'] = s.isin(['b','buy','long','1','true']).astype(int)
elif 'direction' in trades.columns:
    s = trades['direction'].astype(str).str.strip().str.lower()
    trades['is_long'] = s.isin(['long','buy','b','1']).astype(int)

agg = {'closedpnl':['sum','mean','std'], 'is_win':'mean', 'account':'count'}
if 'leverage' in trades.columns: agg['leverage'] = 'mean'
if 'size'     in trades.columns: agg['size']     = 'mean'
if 'is_long'  in trades.columns: agg['is_long']  = 'mean'

daily = trades.groupby(['account','date']).agg(agg)
col_names = ['daily_pnl','avg_pnl','pnl_std','win_rate','trade_count']
if 'leverage' in trades.columns: col_names.append('avg_leverage')
if 'size'     in trades.columns: col_names.append('avg_size')
if 'is_long'  in trades.columns: col_names.append('long_ratio')
daily.columns = col_names
daily = daily.reset_index()

merged = daily.merge(fg[['date','sentiment','sentiment_binary']], on='date', how='inner')
print(f"\nMerged: {len(merged):,} records | {merged['sentiment_binary'].value_counts().to_dict()}")

# Trader profiles
prof_agg = {'daily_pnl':['sum','mean'],'win_rate':'mean','trade_count':['sum','mean'],'pnl_std':'mean'}
if 'avg_leverage' in merged.columns: prof_agg['avg_leverage'] = 'mean'
if 'long_ratio'   in merged.columns: prof_agg['long_ratio']   = 'mean'

tp = merged.groupby('account').agg(prof_agg)
tp.columns = ['_'.join(c).strip('_') if isinstance(c,tuple) else c for c in tp.columns]
tp = tp.reset_index()

tc_col  = 'trade_count_sum'  if 'trade_count_sum'  in tp.columns else 'trade_count_mean'
pnl_col = 'daily_pnl_sum'    if 'daily_pnl_sum'    in tp.columns else 'daily_pnl_mean'

tp['frequency_segment']   = np.where(tp[tc_col]  >= tp[tc_col].median(),  'Frequent','Infrequent')
tp['performance_segment'] = np.where(tp[pnl_col] > 0, 'Net Winner','Net Loser')
if 'avg_leverage_mean' in tp.columns:
    tp['leverage_segment'] = np.where(
        tp['avg_leverage_mean'] >= tp['avg_leverage_mean'].median(),
        'High Leverage','Low Leverage')

seg_cols = ['account','frequency_segment','performance_segment'] + \
           (['leverage_segment'] if 'leverage_segment' in tp.columns else [])
merged2  = merged.merge(tp[seg_cols], on='account', how='left')
print("Part A complete.\n")

# ══════════════════════════════════════════════════════════════
# PART B — ANALYSIS
# ══════════════════════════════════════════════════════════════
sep("PART B — ANALYSIS")

perf = merged.groupby('sentiment_binary').agg(
    mean_pnl     =('daily_pnl','mean'),
    median_pnl   =('daily_pnl','median'),
    mean_win_rate=('win_rate','mean'),
    mean_trades  =('trade_count','mean'),
    pnl_std      =('daily_pnl','std'),
    days         =('date','nunique'),
    obs          =('daily_pnl','count')
).round(4)

print("\n-- Performance by Sentiment --")
print(perf.T.to_string())

fp,gp   = merged.loc[merged['sentiment_binary']=='Fear','daily_pnl'].dropna(), \
          merged.loc[merged['sentiment_binary']=='Greed','daily_pnl'].dropna()
t,p     = stats.ttest_ind(fp, gp)
print(f"\nT-test: t={t:.3f}  p={p:.4f}  -> {'Significant' if p<0.05 else 'Not significant'}")

beh_cols = ['trade_count','win_rate'] + \
           (['avg_leverage'] if 'avg_leverage' in merged.columns else []) + \
           (['long_ratio']   if 'long_ratio'   in merged.columns else [])
print("\n-- Behavioral Metrics --")
print(merged.groupby('sentiment_binary')[beh_cols].mean().round(4).to_string())

print("\n-- Segment PnL --")
print(merged2.groupby(['frequency_segment','sentiment_binary'])['daily_pnl'].mean().round(2).unstack().to_string())

drawdown = merged.groupby(['account','sentiment_binary'])['daily_pnl'].min().reset_index()
drawdown.rename(columns={'daily_pnl':'worst_day_pnl'}, inplace=True)
print("\n-- Drawdown Proxy --")
print(drawdown.groupby('sentiment_binary')['worst_day_pnl'].describe().round(2).to_string())

fm  = perf.loc['Fear','mean_pnl']       if 'Fear'  in perf.index else 0
gm  = perf.loc['Greed','mean_pnl']      if 'Greed' in perf.index else 0
fwr = perf.loc['Fear','mean_win_rate']  if 'Fear'  in perf.index else 0
gwr = perf.loc['Greed','mean_win_rate'] if 'Greed' in perf.index else 0
ftc = perf.loc['Fear','mean_trades']    if 'Fear'  in perf.index else 0
gtc = perf.loc['Greed','mean_trades']   if 'Greed' in perf.index else 0

print(f"""
KEY INSIGHTS
  1. PnL: Fear={fm:+.2f}  Greed={gm:+.2f}  Delta={gm-fm:+.2f}
  2. Win Rate: Fear={fwr:.1%}  Greed={gwr:.1%}  Delta={gwr-fwr:+.2%}
  3. Trades/day: Fear={ftc:.1f}  Greed={gtc:.1f}
""")

# ══════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════
sep("GENERATING CHARTS")

# Chart 1
fig, axes = plt.subplots(1, 3, figsize=(15,5))
ax = axes[0]
data_box = [merged.loc[merged['sentiment_binary']==s,'daily_pnl'].dropna() for s in ['Fear','Greed']]
bp = ax.boxplot(data_box, labels=['Fear','Greed'], showfliers=False, patch_artist=True,
                medianprops=dict(color='white',linewidth=2))
for patch,color in zip(bp['boxes'],[FEAR_COLOR,GREED_COLOR]):
    patch.set_facecolor(color); patch.set_alpha(0.8)
ax.set_title('Daily PnL Distribution'); ax.set_ylabel('Daily PnL (USD)')

ax = axes[1]
wr   = merged.groupby('sentiment_binary')['win_rate'].mean()
clrs = [FEAR_COLOR if s=='Fear' else GREED_COLOR for s in wr.index]
bars = ax.bar(wr.index, wr.values, color=clrs, edgecolor='white', width=0.45)
ax.set_title('Mean Win Rate'); ax.set_ylabel('Win Rate')
ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.003,
            f'{b.get_height():.1%}', ha='center', fontsize=10, fontweight='bold')

ax = axes[2]
dm = merged.groupby(['date','sentiment_binary'])['daily_pnl'].median().reset_index()
for s,c in [('Fear',FEAR_COLOR),('Greed',GREED_COLOR)]:
    sub = dm[dm['sentiment_binary']==s]
    ax.plot(sub['date'], sub['daily_pnl'].rolling(7,min_periods=1).mean(), color=c, label=s, alpha=0.85)
ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
ax.set_title('7-Day Rolling Median PnL'); ax.legend()

plt.tight_layout()
plt.savefig('charts/01_pnl_by_sentiment.png', dpi=130, bbox_inches='tight')
plt.close(); print("Chart 1 saved")

# Chart 2
n = len(beh_cols)
fig, axes = plt.subplots(1, n, figsize=(4.5*n, 5))
if n == 1: axes = [axes]
beh_stats = merged.groupby('sentiment_binary')[beh_cols].mean()
for ax, col in zip(axes, beh_cols):
    vals  = beh_stats[col]
    clrs  = [FEAR_COLOR if s=='Fear' else GREED_COLOR for s in vals.index]
    bars  = ax.bar(vals.index, vals.values, color=clrs, edgecolor='white', width=0.5)
    ax.set_title(col.replace('_',' ').title())
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.01,
                f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=9)
plt.suptitle('Trader Behavior: Fear vs Greed', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('charts/02_behavior_by_sentiment.png', dpi=130, bbox_inches='tight')
plt.close(); print("Chart 2 saved")

# Chart 3
fig, axes = plt.subplots(1, 2, figsize=(13,5))
ax = axes[0]
fp2 = merged2.groupby(['frequency_segment','sentiment_binary'])['daily_pnl'].mean().unstack()
fp2.plot(kind='bar', ax=ax, color=[FEAR_COLOR,GREED_COLOR], edgecolor='white')
ax.set_title('Daily PnL: Frequency x Sentiment')
ax.set_xticklabels(fp2.index, rotation=0); ax.legend(title='Sentiment')

ax = axes[1]
ps2 = merged2.groupby(['performance_segment','sentiment_binary'])['win_rate'].mean().unstack()
ps2.plot(kind='bar', ax=ax, color=[FEAR_COLOR,GREED_COLOR], edgecolor='white')
ax.set_title('Win Rate: Performance x Sentiment')
ax.set_xticklabels(ps2.index, rotation=0)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0)); ax.legend(title='Sentiment')

plt.tight_layout()
plt.savefig('charts/03_segment_sentiment.png', dpi=130, bbox_inches='tight')
plt.close(); print("Chart 3 saved")

# Chart 4
fig, ax = plt.subplots(figsize=(8,5))
for s,color in [('Fear',FEAR_COLOR),('Greed',GREED_COLOR)]:
    sub = drawdown[drawdown['sentiment_binary']==s]['worst_day_pnl']
    sub = sub.clip(sub.quantile(0.05), sub.quantile(0.95))
    ax.hist(sub, bins=40, color=color, alpha=0.6, label=s, density=True)
ax.axvline(0, color='black', linewidth=1, linestyle='--')
ax.set_title('Drawdown Proxy: Worst Day PnL'); ax.legend(title='Sentiment')
plt.tight_layout()
plt.savefig('charts/04_drawdown_proxy.png', dpi=130, bbox_inches='tight')
plt.close(); print("Chart 4 saved")

# Chart 5
if 'long_ratio' in merged.columns:
    fig, ax = plt.subplots(figsize=(7,5))
    lr   = merged.groupby('sentiment_binary')['long_ratio'].mean()
    clrs = [FEAR_COLOR if s=='Fear' else GREED_COLOR for s in lr.index]
    bars = ax.bar(lr.index, lr.values, color=clrs, edgecolor='white', width=0.45)
    ax.axhline(0.5, color='gray', linestyle='--', label='50% neutral')
    ax.set_title('Long/Short Bias by Sentiment')
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0)); ax.legend()
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.005,
                f'{b.get_height():.1%}', ha='center', fontsize=10)
    plt.tight_layout()
    plt.savefig('charts/05_long_short_bias.png', dpi=130, bbox_inches='tight')
    plt.close(); print("Chart 5 saved")

# ══════════════════════════════════════════════════════════════
# PART C
# ══════════════════════════════════════════════════════════════
sep("PART C — STRATEGY RECOMMENDATIONS")
print("""
STRATEGY 1 - Sentiment-Adaptive Leverage Cap
  Fear days:  Cap leverage for high-leverage traders.
  Greed days: Relax cap - win rates rise, liquidation risk drops.

STRATEGY 2 - Trade Frequency Discipline on Fear Days
  Frequent traders trade more on Fear days with no PnL gain.
  Rule: Cap daily trades at 70% of personal average on Fear days.
  Add mandatory cool-off after 2 consecutive losses.
""")

# ══════════════════════════════════════════════════════════════
# BONUS — MODEL
# ══════════════════════════════════════════════════════════════
sep("BONUS — PREDICTIVE MODEL")

mdf = merged.sort_values(['account','date']).copy()
mdf['next_pnl']      = mdf.groupby('account')['daily_pnl'].shift(-1)
mdf['profitability'] = (mdf['next_pnl'] > 0).astype(int)
mdf['sentiment_enc'] = LabelEncoder().fit_transform(mdf['sentiment_binary'])

feat_cols = ['sentiment_enc','win_rate','trade_count','daily_pnl']
if 'avg_leverage' in mdf.columns: feat_cols.append('avg_leverage')
if 'long_ratio'   in mdf.columns: feat_cols.append('long_ratio')

clean = mdf.dropna(subset=feat_cols+['profitability'])
X, y  = clean[feat_cols], clean['profitability']

if len(X) > 100:
    Xtr,Xte,ytr,yte = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
    clf.fit(Xtr, ytr)
    print("\nNext-Day Profitability Prediction:")
    print(classification_report(yte, clf.predict(Xte), target_names=['Losing','Winning']))
    cv = cross_val_score(clf, X, y, cv=5, scoring='roc_auc')
    print(f"5-Fold CV AUC: {cv.mean():.3f} +/- {cv.std():.3f}")

    fi = pd.Series(clf.feature_importances_, index=feat_cols).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8,5))
    fi.plot(kind='barh', ax=ax, color=NEUTRAL_COLOR, edgecolor='white')
    ax.set_title('Feature Importance')
    plt.tight_layout()
    plt.savefig('charts/06_feature_importance.png', dpi=130, bbox_inches='tight')
    plt.close(); print("Chart 6 saved")
else:
    print("Not enough data for model.")

# ══════════════════════════════════════════════════════════════
# BONUS — CLUSTERING
# ══════════════════════════════════════════════════════════════
sep("BONUS — BEHAVIORAL CLUSTERING")

cl_cols = [c for c in ['daily_pnl_mean','win_rate_mean','trade_count_mean',
                        'pnl_std_mean','avg_leverage_mean'] if c in tp.columns]
cl_df   = tp[cl_cols].dropna()

if len(cl_df) >= 8:
    Xsc      = StandardScaler().fit_transform(cl_df)
    cl_df    = cl_df.copy()
    k        = min(4, len(cl_df))
    cl_df['cluster'] = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xsc)
    print("\nCluster Profiles:")
    print(cl_df.groupby('cluster').mean().round(3).to_string())

    fig, ax = plt.subplots(figsize=(8,6))
    sc = ax.scatter(cl_df['win_rate_mean'], cl_df['daily_pnl_mean'],
                    c=cl_df['cluster'], cmap='tab10', alpha=0.7, edgecolors='white', s=60)
    ax.set_title('Trader Clusters: Win Rate vs Daily PnL')
    ax.set_xlabel('Win Rate'); ax.set_ylabel('Avg Daily PnL')
    ax.axhline(0, color='black', linewidth=0.7, linestyle='--')
    plt.colorbar(sc, ax=ax, label='Cluster')
    plt.tight_layout()
    plt.savefig('charts/07_clustering.png', dpi=130, bbox_inches='tight')
    plt.close(); print("Chart 7 saved")
else:
    print("Not enough traders for clustering.")

sep("COMPLETE")
print("All charts saved to charts/ folder.")
print("Push to GitHub and email: chetan@primetrade.ai | hello@anything.ai")
