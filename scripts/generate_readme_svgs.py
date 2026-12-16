"""Generate 900px dual-theme GitHub README SVGs (`assets/{hero,benchmarks}-{light,dark}.svg`).

Follows Google AI-Era / Material 3 visual spec:
  - Exact 900px logical width (`viewBox="0 0 900 H"`) matching GitHub README 1:1
  - 4-color rainbow crown hairline, 2x2 Hero KPI cards, custom cyclotomic phase emblem
  - Vertically stacked full-width benchmark panels (>=14px captions, >=15.5px data rows)
  - Strictly LF-normalized UTF-8 output (`newline="\\n"`)
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"
PHASE1_REPORT = REPO_ROOT / "benchmarks" / "out" / "phase1_report.json"

FONT_SANS = (
    "'Google Sans Flex', 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif"
)


def _theme(dark: bool) -> dict[str, str]:
    if dark:
        return {
            "bg": "#0D1117",
            "card": "#131922",
            "panel": "#161E29",
            "border": "#2A3444",
            "ink": "#F0F6FC",
            "body": "#D0D7E2",
            "muted": "#C2C9D6",
            "blue": "#58A6FF",
            "blue_soft": "#162A44",
            "green": "#3FB950",
            "green_soft": "#132E21",
            "violet": "#BC8CFF",
            "violet_soft": "#281D3D",
            "amber": "#E3B341",
            "amber_soft": "#342812",
            "bar_track": "#212A36",
            "bar_base": "#525D73",
            "glow": "0.14",
        }
    return {
        "bg": "#FFFFFF",
        "card": "#FFFFFF",
        "panel": "#F8FAFC",
        "border": "#E2E8F0",
        "ink": "#18191D",
        "body": "#334155",
        "muted": "#5F6368",
        "blue": "#1A73E8",
        "blue_soft": "#E8F0FE",
        "green": "#188038",
        "green_soft": "#E6F4EA",
        "violet": "#7C3AED",
        "violet_soft": "#F3E8FF",
        "amber": "#B45309",
        "amber_soft": "#FEF3C7",
        "bar_track": "#E8EDF3",
        "bar_base": "#94A3B8",
        "glow": "0.10",
    }


def build_hero_svg(dark: bool, report: dict[str, Any]) -> str:
    t = _theme(dark)
    mode = "dark" if dark else "light"
    p = f"slotgraph-hero-{mode}"

    sw = report["workload_b_qwen25_real_rlwe"]
    wc = report["workload_c_aespa_evalmod_real_rlwe"]
    wa = report["workload_a_bert_qk_tile_real_rlwe"]
    sp_single = float(sw["single_token_vs_shared_baby_abba"]["speedup_median"])
    sp_aespa = float(wc["aespa_two_image_block"]["abba_dual_vs_real_pair"]["speedup_median"])
    sp_bert = float(wa["abba_fused_vs_separate"]["speedup_median"])

    kpis = [
        (
            "REAL RLWE SPEEDUP (9800X3D AVX-512IFMA)",
            f"{sp_single:.2f}x – {sp_bert:.2f}x",
            f"{sp_single:.2f}x Single SwiGLU · {sp_aespa:.2f}x AESPA · {sp_bert:.2f}x BERT Q/K (p=0.0002)",
            t["blue"],
            t["blue_soft"],
        ),
        (
            "CRYPTOGRAPHIC PRECISION (128-BIT HE STD)",
            "19.5 – 30.4 bits",
            "Max L_inf 1.35e-6 across N=2^15 L=12 & N=2^16 L=24",
            t["green"],
            t["green_soft"],
        ),
        (
            "FORMAL PROOF TOWER (INIT-ONLY LEAN 4.37)",
            "51 Theorems · 7/7 Neg",
            "0 Mathlib · 0 sorry · Go DRed-CC v2 emitter · 0.0 HiGHS=CP-SAT",
            t["violet"],
            t["violet_soft"],
        ),
        (
            "CROSS-ISA & ZERO-HEADER CUDA SM_89",
            "0 / 10,000 Mismatches",
            "Scalar == AVX-512IFMA bit-exact · 21 sm_89 NVRTC kernels (0 #inc)",
            t["amber"],
            t["amber_soft"],
        ),
    ]

    cards_svg: list[str] = []
    positions = [(36, 174), (458, 174), (36, 294), (458, 294)]
    for (x, y), (label, val, sub, accent, _soft) in zip(positions, kpis, strict=True):
        cards_svg.append(
            f"""  <g>
    <rect x="{x}" y="{y}" width="406" height="104" rx="14" fill="{t["panel"]}" stroke="{t["border"]}" stroke-width="1.2"/>
    <rect x="{x}" y="{y + 14}" width="4" height="76" rx="2" fill="{accent}"/>
    <text x="{x + 18}" y="{y + 28}" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" letter-spacing="0.6" fill="{accent}">{xml_escape(label)}</text>
    <text x="{x + 18}" y="{y + 62}" font-family="{FONT_SANS}" font-size="25" font-weight="800" fill="{t["ink"]}">{xml_escape(val)}</text>
    <text x="{x + 18}" y="{y + 87}" font-family="{FONT_SANS}" font-size="12.5" font-weight="500" fill="{t["muted"]}">{xml_escape(sub)}</text>
  </g>"""
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 424" width="900" height="424" role="img" aria-labelledby="{p}-t {p}-d">
  <title id="{p}-t">SlotGraph: Proof-Carrying Cross-Layer CKKS Complex-Slot Compiler</title>
  <desc id="{p}-d">DRed-CC v2 E-Graph, Exact HiGHS/CP-SAT ILP, Lean 4.37.0, and Zero-Dep C++20 AVX-512IFMA / sm_89 CUDA Real RNS-CKKS Engine</desc>
  <defs>
    <linearGradient id="{p}-crown" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#3085FF"/>
      <stop offset="22%" stop-color="#7C3AED"/>
      <stop offset="48%" stop-color="#FE53A0"/>
      <stop offset="68%" stop-color="#F9AB00"/>
      <stop offset="86%" stop-color="#01AD57"/>
      <stop offset="100%" stop-color="#3CC5E9"/>
    </linearGradient>
    <clipPath id="{p}-clip">
      <rect x="8" y="8" width="884" height="408" rx="20"/>
    </clipPath>
    <radialGradient id="{p}-glow" cx="50%" cy="0%" r="72%">
      <stop offset="0%" stop-color="#3085FF" stop-opacity="{t["glow"]}"/>
      <stop offset="65%" stop-color="#7C3AED" stop-opacity="0.02"/>
      <stop offset="100%" stop-color="#3085FF" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="{p}-emb-bg" cx="35%" cy="30%" r="75%">
      <stop offset="0%" stop-color="#192E4E"/>
      <stop offset="60%" stop-color="#0C172B"/>
      <stop offset="100%" stop-color="#060B15"/>
    </radialGradient>
    <linearGradient id="{p}-ring" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#60A5FA"/>
      <stop offset="50%" stop-color="#A78BFA"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
  </defs>
  <rect x="8" y="8" width="884" height="408" rx="20" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1.2"/>
  <g clip-path="url(#{p}-clip)">
    <rect x="8" y="8" width="884" height="408" fill="url(#{p}-glow)"/>
    <rect x="8" y="8" width="884" height="4.5" fill="url(#{p}-crown)"/>
  </g>
  <!-- Cyclotomic M = X^(N/4) Complex-Plane Dual-Lane Emblem -->
  <g transform="translate(36, 38)">
    <circle cx="52" cy="52" r="50" fill="url(#{p}-emb-bg)" stroke="#2E5A88" stroke-width="2.2"/>
    <circle cx="52" cy="52" r="36" fill="none" stroke="url(#{p}-ring)" stroke-width="2" stroke-dasharray="5 4" opacity="0.75"/>
    <line x1="16" y1="52" x2="88" y2="52" stroke="#60A5FA" stroke-width="1.6" opacity="0.8"/>
    <line x1="52" y1="16" x2="52" y2="88" stroke="#A78BFA" stroke-width="1.6" opacity="0.8"/>
    <!-- M = exp(i*pi/4) phase vector & conjugate mirror -->
    <line x1="52" y1="52" x2="77" y2="27" stroke="#34D399" stroke-width="3.2" stroke-linecap="round"/>
    <line x1="52" y1="52" x2="77" y2="77" stroke="#FBBF24" stroke-width="2.6" stroke-linecap="round" stroke-dasharray="4 3"/>
    <circle cx="77" cy="27" r="5.5" fill="#34D399" stroke="#FFFFFF" stroke-width="1.5"/>
    <circle cx="77" cy="77" r="4.8" fill="#FBBF24" stroke="#FFFFFF" stroke-width="1.5"/>
    <circle cx="27" cy="27" r="3.6" fill="#60A5FA"/>
    <circle cx="27" cy="77" r="3.6" fill="#A78BFA"/>
    <circle cx="52" cy="52" r="3.5" fill="#FFFFFF"/>
  </g>
  <!-- Title & Subtitle -->
  <text x="158" y="69" font-family="{FONT_SANS}" font-size="34" font-weight="800" fill="{t["ink"]}">SlotGraph</text>
  <rect x="330" y="45" width="76" height="27" rx="13.5" fill="{t["blue_soft"]}"/>
  <text x="368" y="63" text-anchor="middle" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="{t["blue"]}">v1.0.0</text>
  <rect x="414" y="45" width="132" height="27" rx="13.5" fill="{t["blue_soft"]}"/>
  <text x="480" y="63" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{t["blue"]}">CKKS E-GRAPH</text>
  <rect x="554" y="45" width="132" height="27" rx="13.5" fill="{t["green_soft"]}"/>
  <text x="620" y="63" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{t["green"]}">AVX-512IFMA</text>
  <rect x="694" y="45" width="110" height="27" rx="13.5" fill="{t["violet_soft"]}"/>
  <text x="749" y="63" text-anchor="middle" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{t["violet"]}">LEAN 4.37</text>
  <text x="158" y="99" font-family="{FONT_SANS}" font-size="16.5" font-weight="600" fill="{t["body"]}">Proof-Carrying Cross-Layer CKKS Complex-Slot &amp; Matrix Packing Compiler</text>
  <text x="158" y="124" font-family="{FONT_SANS}" font-size="13.5" font-weight="500" fill="{t["muted"]}">Go DRed-CC v2 E-Graph · Exact HiGHS/CP-SAT ILP · C++20 50-bit RNS-CKKS · Zero-Header sm_89 NVRTC</text>
  <text x="158" y="146" font-family="{FONT_SANS}" font-size="12.5" font-weight="500" fill="{t["muted"]}">Jordan D. Endres (Independent Researcher) · MIT Code · CC0-1.0 Proofs/Data · CC-BY-4.0 Monograph</text>
{chr(10).join(cards_svg)}
</svg>
"""


def build_benchmarks_svg(dark: bool, report: dict[str, Any]) -> str:
    t = _theme(dark)
    mode = "dark" if dark else "light"
    p = f"slotgraph-bench-{mode}"

    sw = report["workload_b_qwen25_real_rlwe"]
    wc = report["workload_c_aespa_evalmod_real_rlwe"]
    wa = report["workload_a_bert_qk_tile_real_rlwe"]
    cal_bert = report["hardware_calibrated_ilp"]["bert_base_n16_calibrated"]

    b1_ms = float(sw["unhoisted_b1_median_ms"])
    s1_abba = sw["single_token_vs_shared_baby_abba"]
    d2_abba = sw["dual_stream_per_tok_vs_shared_baby_abba"]
    bqk = wa["abba_fused_vs_separate"]
    aes = wc["aespa_two_image_block"]["abba_dual_vs_real_pair"]
    ev = wc["evalmod_4stage_double_angle"]["abba_dual_vs_real_pair"]
    n4 = sw["narrow_n4_negative_control"]["abba_single_vs_shared_baby"]

    # Panel 1: Real RLWE 9800X3D AVX-512IFMA 8T A/B/B/A Speedups loaded verbatim from phase1_report.json
    rlwe_rows = [
        (
            "Qwen2.5 SwiGLU Dual B=2 vs Unhoisted B1",
            float(sw["dual_per_tok_vs_unhoisted_b1_speedup"]),
            f"{sw['dual_per_tok_vs_unhoisted_b1_speedup']:.2f}x  ({d2_abba['median_candidate_ms']:.0f} vs {b1_ms:,.0f} ms/tok · 26.9b)",
            t["blue"],
        ),
        (
            "Qwen2.5 SwiGLU Single vs Unhoisted B1",
            float(sw["single_vs_unhoisted_b1_speedup"]),
            f"{sw['single_vs_unhoisted_b1_speedup']:.2f}x  ({s1_abba['median_candidate_ms']:.0f} vs {b1_ms:,.0f} ms · 30.2b)",
            t["blue"],
        ),
        (
            "BERT-base Q/K Complex Fusion vs Real",
            float(bqk["speedup_median"]),
            f"{bqk['speedup_median']:.2f}x  ({bqk['median_candidate_ms']:.0f} vs {bqk['median_baseline_ms']:,.0f} ms · p=0.0002)",
            t["green"],
        ),
        (
            "AESPA ResNet-20 Dual DSq vs 2x Real",
            float(aes["speedup_median"]),
            f"{aes['speedup_median']:.2f}x  ({aes['median_candidate_ms']:.0f} vs {aes['median_baseline_ms']:,.0f} ms · p=0.0002)",
            t["green"],
        ),
        (
            "Qwen2.5 SwiGLU Dual B=2 vs Shared B2",
            float(d2_abba["speedup_median"]),
            f"{d2_abba['speedup_median']:.2f}x  ({d2_abba['median_candidate_ms']:.0f} vs {d2_abba['median_baseline_ms']:,.0f} ms/tok · p=0.0002)",
            t["violet"],
        ),
        (
            "Qwen2.5 SwiGLU Single vs Shared B2",
            float(s1_abba["speedup_median"]),
            f"{s1_abba['speedup_median']:.2f}x  ({s1_abba['median_candidate_ms']:.0f} vs {s1_abba['median_baseline_ms']:,.0f} ms · p=0.0002)",
            t["violet"],
        ),
        (
            "4-Stage EvalMod DSq vs 2x Real",
            float(ev["speedup_median"]),
            f"{ev['speedup_median']:.2f}x  ({ev['median_candidate_ms']:.0f} vs {ev['median_baseline_ms']:.0f} ms · 2x less HMult)",
            t["amber"],
        ),
        (
            "Narrow n=4 Neg-Control (Forced Complex)",
            float(n4["speedup_median"]),
            f"{n4['speedup_median']:.2f}x  ({n4['median_candidate_ms']:.0f} vs {n4['median_baseline_ms']:.0f} ms · neutral)",
            t["bar_base"],
        ),
    ]

    p1_bars: list[str] = []
    bar_x = 344
    max_bar_w = 210
    max_val = 2.40
    y0 = 104
    row_h = 38
    for idx, (lbl, val, meta, col) in enumerate(rlwe_rows):
        y = y0 + idx * row_h
        w = max(8.0, (val / max_val) * max_bar_w)
        # 1.0x reference line x
        p1_bars.append(
            f"""  <text x="36" y="{y + 18}" font-family="{FONT_SANS}" font-size="14" font-weight="600" fill="{t["ink"]}">{xml_escape(lbl)}</text>
  <rect x="{bar_x}" y="{y + 4}" width="{max_bar_w}" height="20" rx="6" fill="{t["bar_track"]}"/>
  <rect x="{bar_x}" y="{y + 4}" width="{w:.1f}" height="20" rx="6" fill="{col}"/>
  <text x="{bar_x + max_bar_w + 14}" y="{y + 19}" font-family="{FONT_SANS}" font-size="13" font-weight="600" fill="{t["body"]}">{xml_escape(meta)}</text>"""
        )
    ref_1x = bar_x + (1.0 / max_val) * max_bar_w

    # Panel 2: Hardware-Calibrated Full BERT-base Layer (N=2^16 L=24, d=768, 9800X3D 8T)
    sp_rotom = float(cal_bert["speedup_vs_rotom"])
    sp_thor = float(cal_bert["speedup_vs_thor"])
    sp_duet = float(cal_bert["speedup_vs_duetfhe"])
    sp_moai = float(cal_bert["speedup_vs_moai_same_col_regime"])
    thor_vs_rotom = sp_rotom / sp_thor
    duet_vs_rotom = sp_rotom / sp_duet
    slot_moai_vs_rotom = sp_rotom * sp_moai

    bert_rows = [
        ("Rotom-style Real-Slot Unhoisted", 1.000, "1.00x base  (2,016 rots · 4 boots)", t["bar_base"]),
        (
            "THOR Real-Slot (CCS)",
            thor_vs_rotom,
            f"{thor_vs_rotom:.2f}x  (1,680 rots · 4 boots · {cal_bert['predicted_thor_sec_9800x3d_8t']:.0f}s)",
            t["bar_base"],
        ),
        (
            "DuetFHE Fixed-Layout Dual-Lane",
            duet_vs_rotom,
            f"{duet_vs_rotom:.2f}x  (1,680 rots · 96 conj · 3b)",
            t["amber"],
        ),
        (
            "SlotGraph Joint E-Graph + ILP (3b)",
            sp_rotom,
            f"{sp_rotom:.2f}x vs Rotom · {sp_thor:.2f}x vs THOR",
            t["blue"],
        ),
        (
            "SlotGraph + MOAI Col-Packed Regime",
            slot_moai_vs_rotom,
            f"{sp_moai:.2f}x over MOAI (0.0 HiGHS=CP-SAT)",
            t["green"],
        ),
    ]
    p2_y = 446
    p2_bars: list[str] = []
    p2_max = 2.10
    for idx, (lbl, val, meta, col) in enumerate(bert_rows):
        y = p2_y + 62 + idx * 38
        w = max(8.0, (val / p2_max) * max_bar_w)
        p2_bars.append(
            f"""  <text x="36" y="{y + 18}" font-family="{FONT_SANS}" font-size="14" font-weight="600" fill="{t["ink"]}">{xml_escape(lbl)}</text>
  <rect x="{bar_x}" y="{y + 4}" width="{max_bar_w}" height="20" rx="6" fill="{t["bar_track"]}"/>
  <rect x="{bar_x}" y="{y + 4}" width="{w:.1f}" height="20" rx="6" fill="{col}"/>
  <text x="{bar_x + max_bar_w + 14}" y="{y + 19}" font-family="{FONT_SANS}" font-size="13" font-weight="600" fill="{t["body"]}">{xml_escape(meta)}</text>"""
        )

    total_h = 742
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {total_h}" width="900" height="{total_h}" role="img" aria-labelledby="{p}-t {p}-d">
  <title id="{p}-t">SlotGraph Measured Ryzen 7 9800X3D AVX-512IFMA Real RLWE &amp; Calibrated ILP Benchmarks</title>
  <desc id="{p}-d">Real secret-key encrypted A/B/B/A speedups at N=2^15 L=12 and calibrated full-layer BERT-base speedups at N=2^16 L=24</desc>
  <defs>
    <linearGradient id="{p}-crown" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#3085FF"/>
      <stop offset="50%" stop-color="#7C3AED"/>
      <stop offset="100%" stop-color="#01AD57"/>
    </linearGradient>
    <clipPath id="{p}-clip">
      <rect x="8" y="8" width="884" height="{total_h - 16}" rx="20"/>
    </clipPath>
  </defs>
  <rect x="8" y="8" width="884" height="{total_h - 16}" rx="20" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1.2"/>
  <g clip-path="url(#{p}-clip)">
    <rect x="8" y="8" width="884" height="4" fill="url(#{p}-crown)"/>
  </g>
  <!-- Panel 1 Header -->
  <text x="36" y="48" font-family="{FONT_SANS}" font-size="19" font-weight="800" fill="{t["ink"]}">1. Real Secret-Key RLWE Interleaved A/B/B/A Speedups (N=2^15, L=12, 8T AVX-512IFMA)</text>
  <text x="36" y="72" font-family="{FONT_SANS}" font-size="13.5" font-weight="500" fill="{t["muted"]}">128-bit HE Std (log2 QP=755, sigma=3.2) · n_boot=5,000 paired bootstrap · 0 B GPU · max L_inf=1.35e-6 vs float64</text>
  <line x1="{ref_1x:.1f}" y1="98" x2="{ref_1x:.1f}" y2="{y0 + len(rlwe_rows) * row_h - 6}" stroke="{t["muted"]}" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.65"/>
  <text x="{ref_1x:.1f}" y="93" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="{t["muted"]}">1.0x</text>
{chr(10).join(p1_bars)}
  <!-- Divider -->
  <line x1="36" y1="422" x2="864" y2="422" stroke="{t["border"]}" stroke-width="1.2"/>
  <!-- Panel 2 Header -->
  <text x="36" y="{p2_y + 16}" font-family="{FONT_SANS}" font-size="19" font-weight="800" fill="{t["ink"]}">2. Hardware-Calibrated Full BERT-base Layer (d=768, N=2^16 L=24, log2 QP=1553)</text>
  <text x="36" y="{p2_y + 40}" font-family="{FONT_SANS}" font-size="13.5" font-weight="500" fill="{t["muted"]}">Measured 9800X3D AVX-512IFMA primitive weights fed into HiGHS + CP-SAT (0.0 gap) · Schedule 100% preserved</text>
{chr(10).join(p2_bars)}
  <!-- Footer -->
  <text x="36" y="{total_h - 24}" font-family="{FONT_SANS}" font-size="12.5" font-weight="500" fill="{t["muted"]}">SlotGraph v1.0.0 · Source: benchmarks/out/phase1_report.json · 0/10,000 ISA mismatches · 21 sm_89 NVRTC kernels</text>
</svg>
"""


def main() -> None:
    report: dict[str, Any] = json.loads(PHASE1_REPORT.read_text(encoding="utf-8"))
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    files = {
        "hero-light.svg": build_hero_svg(dark=False, report=report),
        "hero-dark.svg": build_hero_svg(dark=True, report=report),
        "benchmarks-light.svg": build_benchmarks_svg(dark=False, report=report),
        "benchmarks-dark.svg": build_benchmarks_svg(dark=True, report=report),
    }
    for name, content in files.items():
        ET.fromstring(content)  # Strict XML well-formedness gate (GitHub <img> requirement)
        (ASSETS_DIR / name).write_text(content, encoding="utf-8", newline="\n")
        print(f"Wrote {ASSETS_DIR / name} ({len(content)} B, valid XML)")


if __name__ == "__main__":
    main()
