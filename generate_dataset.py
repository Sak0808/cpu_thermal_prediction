"""
Server Thermal Dataset Generator — v3 (Realistic Physics)
==========================================================
Rows   : 60,480  (7 days × 8,640 rows/day)
Interval: 10 seconds
Pattern : Precondition_128k → Write_128k → Read_128k →
          Precondition_4k  → Randwrite_4k → Randread_4k → Randrw_4k

Key physics improvements over v1/v2
─────────────────────────────────────────────────────────────────────────
1. REALISTIC TIME CONSTANTS (root-cause fix for OOD snap-to-95°C):
     CPU  : tau = 700s  (~12 min) → 95% of ss reached in ~35 min ✓
     DIMM : tau = 1800s (~30 min) → 95% of ss reached in ~90 min ✓
     Disk : tau = 3600s (~60 min) → 95% of ss reached in ~3 hrs   ✓
   Previously tau=90s meant CPU reached steady-state in ONE 5-min
   resampled step, so the model never saw any ramp-up rows.

2. TEMPERATURE CORRELATED WITH CPU UTILISATION:
   cpu_ss = 35 + heat*10 + (cpu_pct/100) * heat * 70
   → Same workload at 45% util ≈ 76°C; at 85% util ≈ 96°C
   → Model learns the FULL temperature range per workload

3. CHASSIS THERMAL COUPLING:
   CPU waste heat bleeds into DIMM (+25%) and Disk (+10%)
   → Cross-component correlation is realistic

4. CPU UTILISATION REACHES UP TO 98% (Randrw_4k)
   MEM PRESSURE REACHES UP TO 0.95  (Randrw_4k)

5. ALL THREE THRESHOLDS CROSSED ORGANICALLY:
   CPU ≥ 98°C  : Randrw_4k  at cpu_pct ≥ 82%
   DIMM ≥ 95°C : Randrw_4k  at mem_pres ≥ 0.88 & cpu ≥ 98°C
   Disk ≥ 85°C : Randwrite_4k at cpu_pct ≥ 78% and Randrw_4k blocks
"""

import pandas as pd
import numpy as np

rng = np.random.default_rng(42)

# ── Dataset config ─────────────────────────────────────────────────────────────
TOTAL_MEM_MB = 127_491
TOTAL_ROWS   = 7 * 24 * 360       # 60,480
START_TS     = pd.Timestamp('2026-03-18 00:00:00')

# ── Thermal time constants ─────────────────────────────────────────────────────
# Formula: alpha = 1 - exp(-dt / tau),  dt = 10 seconds
# At steady-state fraction f after time t: f = 1 - exp(-t/tau)
CPU_ALPHA  = 1 - np.exp(-10 / 700)    # ≈ 0.01418  (tau = 700s  / ~12 min)
DIMM_ALPHA = 1 - np.exp(-10 / 1_800)  # ≈ 0.00554  (tau = 1800s / ~30 min)
DISK_ALPHA = 1 - np.exp(-10 / 3_600)  # ≈ 0.00277  (tau = 3600s / ~60 min)

# Chassis ambient coupling: excess CPU heat bleeds into DIMM and Disk
CHASSIS_DIMM = 0.25    # 25% of (cpu_temp − 40°C) added to DIMM ss target
CHASSIS_DISK = 0.10    # 10% of (cpu_temp − 40°C) added to Disk ss target

# ── Workload definitions ───────────────────────────────────────────────────────
SEQUENCE = [
    'Precondition_128k',
    'Write_128k',
    'Read_128k',
    'Precondition_4k',
    'Randwrite_4k',
    'Randread_4k',
    'Randrw_4k',
]

BLOCK_ROWS = {
    'Precondition_128k': 2 * 360,   #  720 rows = 2 hours
    'Write_128k':        3 * 360,   # 1080 rows = 3 hours
    'Read_128k':         3 * 360,   # 1080 rows = 3 hours
    'Precondition_4k':   2 * 360,   #  720 rows = 2 hours
    'Randwrite_4k':      4 * 360,   # 1440 rows = 4 hours
    'Randread_4k':       4 * 360,   # 1440 rows = 4 hours
    'Randrw_4k':         4 * 360,   # 1440 rows = 4 hours
}   # 1 cycle = 22 hours = 7,920 rows → 7.636 cycles in 7 days

IO_HEAT = {   # workload thermal intensity (used in ss formulas)
    'Precondition_128k': 0.55,
    'Write_128k':        0.80,
    'Read_128k':         0.65,
    'Precondition_4k':   0.50,
    'Randwrite_4k':      1.00,
    'Randread_4k':       0.70,
    'Randrw_4k':         0.95,
}

CPU_PCT_RANGE = {   # (User% + System%) per workload
    'Precondition_128k': (15,  35),
    'Write_128k':        (25,  60),
    'Read_128k':         (20,  50),
    'Precondition_4k':   (30,  55),
    'Randwrite_4k':      (45,  85),
    'Randread_4k':       (40,  75),
    'Randrw_4k':         (60,  98),
}

MEM_PRES_RANGE = {
    'Precondition_128k': (0.30, 0.45),
    'Write_128k':        (0.40, 0.60),
    'Read_128k':         (0.20, 0.40),
    'Precondition_4k':   (0.30, 0.45),
    'Randwrite_4k':      (0.55, 0.75),
    'Randread_4k':       (0.45, 0.65),
    'Randrw_4k':         (0.70, 0.95),
}

SYS_FRACTION = {   # System% as fraction of total active CPU
    'Precondition_128k': (0.30, 0.50),
    'Write_128k':        (0.35, 0.55),
    'Read_128k':         (0.40, 0.60),
    'Precondition_4k':   (0.30, 0.50),
    'Randwrite_4k':      (0.40, 0.60),
    'Randread_4k':       (0.45, 0.65),
    'Randrw_4k':         (0.35, 0.55),
}

# ── Steady-state temperature formulas ──────────────────────────────────────────
# WHY these formulas:
#   Temperature must be a function of BOTH workload AND utilisation.
#   This ensures the model learns the full temperature range for each workload
#   during the ramp-up phase, eliminating the OOD snap-to-steady-state problem.

def cpu_ss(wl: str, cpu_pct: float) -> float:
    """
    CPU steady-state: ambient(35) + workload_base(h×10) + util_contrib(pct/100 × h×70)
    Verification:
      Precondition_128k @ 25% →  35 + 5.5  + 9.6  =  50.1°C
      Randwrite_4k      @ 65% →  35 + 10.0 + 45.5 =  90.5°C
      Randrw_4k         @ 79% →  35 + 9.5  + 52.5 =  97.0°C  ← threshold
      Randrw_4k         @ 98% →  35 + 9.5  + 65.1 = 109.6°C
    """
    h = IO_HEAT[wl]
    return 35.0 + h * 10.0 + (cpu_pct / 100.0) * h * 70.0


def dimm_ss(wl: str, mem_pres: float, cpu_temp: float) -> float:
    """
    DIMM steady-state: base + mem_pressure_contrib + chassis coupling
    Verification:
      Precondition_128k @ mem=0.375, cpu=50  →  28 + 4.4 + 20.6 + 2.5  =  55.5°C
      Randwrite_4k      @ mem=0.65,  cpu=90  →  28 + 8.0 + 35.8 + 12.5 =  84.3°C
      Randrw_4k         @ mem=0.90,  cpu=100 →  28 + 7.6 + 49.5 + 15.0 = 100.1°C ← above threshold
    """
    h = IO_HEAT[wl]
    chassis = CHASSIS_DIMM * max(0.0, cpu_temp - 40.0)
    return 28.0 + h * 8.0 + mem_pres * 55.0 + chassis


def disk_ss(wl: str, cpu_pct: float, cpu_temp: float) -> float:
    """
    Disk steady-state: IO base + IO*util contrib + chassis coupling
    Verification:
      Precondition_128k @ cpu_pct=25%, cpu=50 →  32 + 13.75 +  4.1 + 1.0 =  50.9°C
      Randwrite_4k      @ cpu_pct=65%, cpu=90 →  32 + 25.0  + 19.5 + 5.0 =  81.5°C
      Randwrite_4k      @ cpu_pct=80%, cpu=98 →  32 + 25.0  + 24.0 + 5.8 =  86.8°C ← above threshold
      Randrw_4k         @ cpu_pct=90%, cpu=104→  32 + 23.75 + 25.7 + 6.4 =  87.8°C ← above threshold
    """
    h = IO_HEAT[wl]
    chassis = CHASSIS_DISK * max(0.0, cpu_temp - 40.0)
    return 32.0 + h * 25.0 + (cpu_pct / 100.0) * h * 30.0 + chassis


# NVMe per-drive offsets from disk_ss (°C).
# Drive 0 runs cooler (front bay, better airflow); Drive 4 is hottest.
# disk_max_temp = disk_ss + 3°C (approximately)
NVME_SS_OFFSETS = np.array([-8.0, 0.0, 1.0, 2.0, 3.0])

# ── Build schedule ─────────────────────────────────────────────────────────────
schedule = []
total_scheduled = 0
while total_scheduled < TOTAL_ROWS:
    for wl in SEQUENCE:
        n = min(BLOCK_ROWS[wl], TOTAL_ROWS - total_scheduled)
        schedule.append((wl, n))
        total_scheduled += n
        if total_scheduled >= TOTAL_ROWS:
            break

assert sum(n for _, n in schedule) == TOTAL_ROWS, "Row count mismatch"
print(f"Schedule: {len(schedule)} blocks, {TOTAL_ROWS:,} rows ({TOTAL_ROWS/8640:.1f} days)")

# ── Simulate ───────────────────────────────────────────────────────────────────
rows_out = []
ts = START_TS

# Initial state: server coming up from overnight idle (cold)
cpu_t         = 38.0
dimm_t        = 28.0
nvme          = np.array([30.0, 38.0, 37.0, 38.0, 39.0], dtype=float)
cpu_pct_now   = 20.0
mem_pres_now  = 0.32

for wl, n_rows in schedule:
    cpu_lo,  cpu_hi  = CPU_PCT_RANGE[wl]
    mem_lo,  mem_hi  = MEM_PRES_RANGE[wl]
    sys_lo,  sys_hi  = SYS_FRACTION[wl]

    # Block-level target (drawn once; utilization reverts to this mean)
    cpu_block_target = float(rng.uniform(cpu_lo, cpu_hi))
    mem_block_target = float(rng.uniform(mem_lo, mem_hi))

    for i in range(n_rows):
        # ── Mean-reverting AR(1) utilisation within block ────────────────────
        cpu_pct_now  += float(rng.normal(0, 0.8))  + 0.02 * (cpu_block_target - cpu_pct_now)
        mem_pres_now += float(rng.normal(0, 0.004)) + 0.01 * (mem_block_target - mem_pres_now)
        cpu_pct_now  = float(np.clip(cpu_pct_now,  cpu_lo * 0.92, min(99.0, cpu_hi * 1.03)))
        mem_pres_now = float(np.clip(mem_pres_now, mem_lo * 0.92, mem_hi * 1.03))

        # ── Compute steady-state targets (current cpu_t feeds DIMM/Disk coupling)
        ss_c = cpu_ss(wl,  cpu_pct_now)
        ss_d = dimm_ss(wl, mem_pres_now, cpu_t)   # coupling uses live cpu_t
        ss_k = disk_ss(wl, cpu_pct_now,  cpu_t)

        # ── Advance thermal states: T += alpha*(ss - T) + noise ─────────────
        cpu_t  += CPU_ALPHA  * (ss_c - cpu_t)  + float(rng.normal(0, 0.12))
        dimm_t += DIMM_ALPHA * (ss_d - dimm_t) + float(rng.normal(0, 0.06))
        for d in range(5):
            ss_nvme_d = ss_k + NVME_SS_OFFSETS[d]
            nvme[d]  += DISK_ALPHA * (ss_nvme_d - nvme[d]) + float(rng.normal(0, 0.05))

        # ── CPU usage columns ────────────────────────────────────────────────
        total_act = float(np.clip(
            rng.normal(cpu_pct_now, 1.5),
            max(0.5, cpu_lo * 0.90),
            min(99.0, cpu_hi * 1.03)
        ))
        sys_frac  = float(rng.uniform(sys_lo, sys_hi))
        sys_pct   = round(total_act * sys_frac,       2)
        user_pct  = round(total_act - sys_pct,        2)
        idle_pct  = round(max(0.0, 100.0 - total_act), 2)

        # ── Memory columns ───────────────────────────────────────────────────
        used_mb = float(np.clip(
            mem_pres_now * TOTAL_MEM_MB + rng.normal(0, 150),
            3_000, 0.95 * TOTAL_MEM_MB
        ))
        free_mb = int(max(0, TOTAL_MEM_MB - used_mb))
        shr_mb  = int(np.clip(rng.normal(35 + IO_HEAT[wl] * 20, 3), 30, 80))
        buf_mb  = int(np.clip(rng.normal(1_500, 80), 1_200, 2_000))
        avl_mb  = int(free_mb + rng.integers(0, 400))

        # ── DIMM channel split (A slightly cooler, E slightly warmer) ────────
        # Narrow A/E offset: ±0.8°C per channel so dimm_avg is smooth at 10s level
        dimm_a = round(float(dimm_t) + float(rng.uniform(-0.8,  0.2)), 2)
        dimm_e = round(float(dimm_t) + float(rng.uniform(-0.2,  0.8)), 2)

        rows_out.append({
            'Timestamp':           ts.strftime('%Y-%m-%d %H:%M:%S.000'),
            'User%':               user_pct,
            'System%':             sys_pct,
            'Idle%':               idle_pct,
            'Used_Memory_MB':      round(used_mb, 3),
            'Free_Memory_MB':      free_mb,
            'Shared_Memory_MB':    shr_mb,
            'Buffer_Cache_MB':     buf_mb,
            'Available_Memory_MB': avl_mb,
            'Workload_Type':       wl,
            'CPU_Temp_C':          round(float(cpu_t), 1),
            'DIMMA~DTemp':         dimm_a,
            'DIMME~HTemp':         dimm_e,
            'nvme0n1_temp':        round(float(nvme[0]), 1),
            'nvme1n1_temp':        round(float(nvme[1]), 1),
            'nvme2n1_temp':        round(float(nvme[2]), 1),
            'nvme3n1_temp':        round(float(nvme[3]), 1),
            'nvme4n1_temp':        round(float(nvme[4]), 1),
        })
        ts += pd.Timedelta(seconds=10)

df = pd.DataFrame(rows_out)

# ── Validation ─────────────────────────────────────────────────────────────────
df['_dimm_avg']    = (df['DIMMA~DTemp'] + df['DIMME~HTemp']) / 2
df['_disk_max']    = df[['nvme0n1_temp','nvme1n1_temp','nvme2n1_temp','nvme3n1_temp','nvme4n1_temp']].max(axis=1)
df['_cpu_tot_pct'] = df['User%'] + df['System%']
df['_mem_pres']    = df['Used_Memory_MB'] / TOTAL_MEM_MB

print(f"\n{'='*60}")
print(f"VALIDATION REPORT")
print(f"{'='*60}")
print(f"\nRows: {len(df):,}")
print(f"Date: {df['Timestamp'].iloc[0]}  →  {df['Timestamp'].iloc[-1]}")

print(f"\n{'─'*40}")
print("Temperature ranges:")
print(f"  CPU  : {df['CPU_Temp_C'].min():.1f} – {df['CPU_Temp_C'].max():.1f}°C  (threshold 98°C)")
print(f"  DIMM : {df['_dimm_avg'].min():.1f} – {df['_dimm_avg'].max():.1f}°C  (threshold 95°C)")
print(f"  Disk : {df['_disk_max'].min():.1f} – {df['_disk_max'].max():.1f}°C  (threshold 85°C)")

print(f"\n{'─'*40}")
print("Utilisation ranges:")
print(f"  cpu_total_pct : {df['_cpu_tot_pct'].min():.1f} – {df['_cpu_tot_pct'].max():.1f}%")
print(f"  mem_pressure  : {df['_mem_pres'].min():.3f} – {df['_mem_pres'].max():.3f}")

print(f"\n{'─'*40}")
print("Threshold crossings:")
print(f"  CPU  >= 98°C : {(df['CPU_Temp_C'] >= 98).sum():,} rows")
print(f"  DIMM >= 95°C : {(df['_dimm_avg']  >= 95).sum():,} rows")
print(f"  Disk >= 85°C : {(df['_disk_max']  >= 85).sum():,} rows")

print(f"\n{'─'*40}")
print("Max consecutive 10-second temperature jump (smoothness check):")
print(f"  CPU  : {df['CPU_Temp_C'].diff().abs().max():.3f}°C  (target < 1.5°C)")
print(f"  DIMM : {df['_dimm_avg'].diff().abs().max():.3f}°C  (target < 0.5°C)")
print(f"  Disk : {df['_disk_max'].diff().abs().max():.3f}°C  (target < 0.3°C)")

print(f"\n{'─'*40}")
print("Per-workload stats (mean ± std, full range):")
print(f"  {'Workload':22s}  {'CPU temp':>18s}  {'CPU util%':>18s}  {'DIMM':>16s}  {'Disk':>16s}")
for wl in SEQUENCE:
    g = df[df['Workload_Type'] == wl]
    cpu_m, cpu_s = g['CPU_Temp_C'].mean(), g['CPU_Temp_C'].std()
    cpu_min, cpu_max = g['CPU_Temp_C'].min(), g['CPU_Temp_C'].max()
    uti_m = g['_cpu_tot_pct'].mean()
    uti_min, uti_max = g['_cpu_tot_pct'].min(), g['_cpu_tot_pct'].max()
    dim_m = g['_dimm_avg'].mean()
    dsk_m = g['_disk_max'].mean()
    print(f"  {wl:22s}  {cpu_m:5.1f}±{cpu_s:4.1f}°C [{cpu_min:.0f}–{cpu_max:.0f}]"
          f"  {uti_m:5.1f}% [{uti_min:.0f}–{uti_max:.0f}]"
          f"  DIMM:{dim_m:5.1f}°C  Disk:{dsk_m:5.1f}°C")

print(f"\n{'─'*40}")
print("Correlation check (cpu_pct vs cpu_temp):")
corr = df[['_cpu_tot_pct','CPU_Temp_C']].corr().iloc[0,1]
print(f"  Pearson r = {corr:.4f}  (target > 0.85)")

# Drop helper columns, save
df.drop(columns=['_dimm_avg','_disk_max','_cpu_tot_pct','_mem_pres'], inplace=True)
df.to_csv('/home/claude/dataset.csv', index=False)
print(f"\n✅ Saved dataset.csv ({len(df):,} rows)")
