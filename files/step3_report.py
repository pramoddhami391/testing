"""
STEP 3 — REPORT GENERATOR
Reads from the SQLite database, runs analytics queries,
generates charts, and produces a dated PDF report.
"""

import sqlite3
import pandas as pd
import matplotlib
matplotlib.use("Agg")                                # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import logging
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                 Table, TableStyle, Image, HRFlowable)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

log = logging.getLogger(__name__)

# ── color palette (consistent across charts and PDF) ─────────────────────────
BLUE    = "#2E75B6"
TEAL    = "#1D9E75"
AMBER   = "#BA7517"
CORAL   = "#D85A30"
PURPLE  = "#534AB7"
GRAY    = "#888780"
COLORS  = [BLUE, TEAL, AMBER, CORAL, PURPLE, GRAY]


# ─────────────────────────────────────────────────────────────────────────────
# ANALYTICS QUERIES
# ─────────────────────────────────────────────────────────────────────────────

def load_data(db_path: str = "data/db/hospital.db") -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df   = pd.read_sql("SELECT * FROM patients", conn)
    conn.close()
    log.info(f"REPORT | loaded {len(df)} total rows from DB")
    return df


def compute_summary(df: pd.DataFrame) -> dict:
    return {
        "total_patients"     : len(df),
        "avg_billing"        : round(df["Billing Amount"].mean(), 2),
        "avg_stay"           : round(pd.to_numeric(df["Length of Stay"],
                                     errors="coerce").mean(), 1),
        "most_common_cond"   : df["Medical Condition"].mode()[0],
        "emergency_pct"      : round(
            (df["Admission Type"] == "Emergency").mean() * 100, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CHART GENERATORS  (each saves a PNG, path returned for PDF embedding)
# ─────────────────────────────────────────────────────────────────────────────

def chart_conditions(df, out="reports/chart_conditions.png"):
    counts = df["Medical Condition"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.barh(counts.index, counts.values,
                   color=COLORS[:len(counts)], height=0.6)
    ax.bar_label(bars, padding=4, fontsize=9, color="#333")
    ax.set_xlabel("Number of patients", fontsize=9)
    ax.set_title("Patients by Medical Condition", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


def chart_admission_types(df, out="reports/chart_admission.png"):
    counts = df["Admission Type"].value_counts()
    fig, ax = plt.subplots(figsize=(4, 4))
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index,
        colors=COLORS[:len(counts)],
        autopct="%1.1f%%", startangle=90,
        textprops={"fontsize": 9}
    )
    ax.set_title("Admission Types", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


def chart_billing_by_condition(df, out="reports/chart_billing.png"):
    avg = (df.groupby("Medical Condition")["Billing Amount"]
             .mean().sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(avg.index, avg.values,
                  color=COLORS[:len(avg)], width=0.6)
    ax.bar_label(bars, fmt="$%.0f", padding=3, fontsize=8)
    ax.set_ylabel("Avg Billing ($)", fontsize=9)
    ax.set_title("Average Billing Amount by Condition", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=15, fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


def chart_age_groups(df, out="reports/chart_age.png"):
    if "Age Group" not in df.columns:
        df["Age Group"] = pd.cut(
            pd.to_numeric(df["Age"], errors="coerce"),
            bins=[0, 17, 35, 60, 200],
            labels=["Child (0-17)", "Young Adult (18-35)",
                    "Adult (36-60)", "Senior (60+)"]
        )
    counts = df["Age Group"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.bar(counts.index, counts.values,
                  color=TEAL, alpha=0.85, width=0.5)
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_ylabel("Patients", fontsize=9)
    ax.set_title("Patient Distribution by Age Group", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


def chart_test_results(df, out="reports/chart_results.png"):
    counts = df["Test Results"].value_counts()
    color_map = {"Normal": TEAL, "Abnormal": CORAL, "Inconclusive": AMBER}
    bar_colors = [color_map.get(c, GRAY) for c in counts.index]
    fig, ax = plt.subplots(figsize=(5, 3))
    bars = ax.bar(counts.index, counts.values, color=bar_colors, width=0.5)
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.set_title("Test Results Distribution", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# PDF BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_pdf(df: pd.DataFrame, summary: dict, charts: list, date_str: str):
    os.makedirs("reports", exist_ok=True)
    out_path = f"reports/hospital_report_{date_str}.pdf"
    doc      = SimpleDocTemplate(out_path, pagesize=A4,
                                  leftMargin=2*cm, rightMargin=2*cm,
                                  topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()

    # custom styles
    title_style = ParagraphStyle("title", parent=styles["Title"],
                                  fontSize=20, textColor=colors.HexColor(BLUE),
                                  spaceAfter=4, alignment=TA_CENTER)
    sub_style   = ParagraphStyle("sub", parent=styles["Normal"],
                                  fontSize=10, textColor=colors.HexColor(GRAY),
                                  alignment=TA_CENTER, spaceAfter=12)
    h2_style    = ParagraphStyle("h2", parent=styles["Heading2"],
                                  fontSize=13, textColor=colors.HexColor(BLUE),
                                  spaceBefore=14, spaceAfter=6)
    body_style  = ParagraphStyle("body", parent=styles["Normal"],
                                  fontSize=9, leading=14)

    story = []

    # ── header ────────────────────────────────────────────────────────────────
    story.append(Paragraph("Healthcare Analytics Pipeline", title_style))
    story.append(Paragraph(f"Daily Report — {date_str}  |  Auto-generated", sub_style))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=colors.HexColor(BLUE), spaceAfter=12))

    # ── summary cards (table used as a grid) ──────────────────────────────────
    story.append(Paragraph("Executive Summary", h2_style))
    card_data = [
        ["Total Patients", "Avg Billing", "Avg Stay", "Top Condition", "Emergency %"],
        [
            str(summary["total_patients"]),
            f"${summary['avg_billing']:,}",
            f"{summary['avg_stay']} days",
            summary["most_common_cond"],
            f"{summary['emergency_pct']}%",
        ]
    ]
    card_table = Table(card_data, colWidths=[3.2*cm]*5)
    card_table.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (-1,0), colors.HexColor(BLUE)),
        ("TEXTCOLOR",    (0,0), (-1,0), colors.white),
        ("FONTNAME",     (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",     (0,0), (-1,0), 8),
        ("BACKGROUND",   (0,1), (-1,1), colors.HexColor("#E6F1FB")),
        ("FONTNAME",     (0,1), (-1,1), "Helvetica-Bold"),
        ("FONTSIZE",     (0,1), (-1,1), 11),
        ("TEXTCOLOR",    (0,1), (-1,1), colors.HexColor(BLUE)),
        ("ALIGN",        (0,0), (-1,-1), "CENTER"),
        ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
        ("ROWBACKGROUNDS",(0,0),(-1,-1), [colors.HexColor(BLUE), colors.HexColor("#E6F1FB")]),
        ("GRID",         (0,0), (-1,-1), 0.3, colors.white),
        ("TOPPADDING",   (0,0), (-1,-1), 8),
        ("BOTTOMPADDING",(0,0), (-1,-1), 8),
        ("ROUNDEDCORNERS", [4]),
    ]))
    story.append(card_table)
    story.append(Spacer(1, 14))

    # ── charts ────────────────────────────────────────────────────────────────
    story.append(Paragraph("Patient Analysis", h2_style))
    # row 1: conditions + admission pie side by side
    img_row1 = Table(
        [[Image(charts[0], width=9*cm, height=5.5*cm),
          Image(charts[1], width=6*cm, height=5.5*cm)]],
        colWidths=[9*cm, 6*cm]
    )
    img_row1.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                                   ("LEFTPADDING",(0,0),(-1,-1),0),
                                   ("RIGHTPADDING",(0,0),(-1,-1),0)]))
    story.append(img_row1)
    story.append(Spacer(1, 8))

    # row 2: billing + age groups
    img_row2 = Table(
        [[Image(charts[2], width=8*cm, height=5*cm),
          Image(charts[3], width=8*cm, height=5*cm)]],
        colWidths=[8*cm, 8*cm]
    )
    img_row2.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                                   ("LEFTPADDING",(0,0),(-1,-1),0),
                                   ("RIGHTPADDING",(0,0),(-1,-1),0)]))
    story.append(img_row2)
    story.append(Spacer(1, 8))

    # row 3: test results full width
    story.append(Image(charts[4], width=10*cm, height=5*cm))
    story.append(Spacer(1, 14))

    # ── top 10 patients table ─────────────────────────────────────────────────
    story.append(Paragraph("Top 10 Patients by Billing Amount", h2_style))
    top10 = (df.nlargest(10, "Billing Amount")
               [["Name","Age","Medical Condition","Admission Type","Billing Amount"]]
               .copy())
    top10["Billing Amount"] = top10["Billing Amount"].apply(lambda x: f"${x:,.2f}")

    tbl_data  = [top10.columns.tolist()] + top10.values.tolist()
    tbl       = Table(tbl_data, colWidths=[4*cm,1.5*cm,4*cm,3*cm,3.5*cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  colors.HexColor(BLUE)),
        ("TEXTCOLOR",     (0,0), (-1,0),  colors.white),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 8),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [colors.white, colors.HexColor("#F5F5F5")]),
        ("GRID",          (0,0), (-1,-1), 0.3, colors.HexColor("#CCCCCC")),
        ("TOPPADDING",    (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("ALIGN",         (1,0), (1,-1),  "CENTER"),
        ("ALIGN",         (4,0), (4,-1),  "RIGHT"),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 14))

    # ── footer ────────────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5,
                             color=colors.HexColor(GRAY), spaceBefore=8))
    story.append(Paragraph(
        f"Auto-generated by Healthcare Analytics Pipeline · {datetime.now().strftime('%Y-%m-%d %H:%M')} · "
        "Do not distribute",
        ParagraphStyle("footer", parent=styles["Normal"],
                        fontSize=7, textColor=colors.HexColor(GRAY),
                        alignment=TA_CENTER)
    ))

    doc.build(story)
    log.info(f"REPORT | PDF saved → {out_path}")
    print(f"[REPORT] PDF saved → {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# MAIN REPORT RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_report(db_path: str = "data/db/hospital.db"):
    date_str = datetime.today().strftime("%Y-%m-%d")
    print("\n" + "="*50)
    print("  HEALTHCARE PIPELINE — REPORT STAGE")
    print("="*50)

    df      = load_data(db_path)
    summary = compute_summary(df)

    print("\n--- Summary ---")
    for k, v in summary.items():
        print(f"  {k:<25}: {v}")

    # Ensure report directory exists before writing charts and PDF
    os.makedirs("reports", exist_ok=True)

    print("\n--- Generating charts ---")
    charts = [
        chart_conditions(df),
        chart_admission_types(df),
        chart_billing_by_condition(df),
        chart_age_groups(df),
        chart_test_results(df),
    ]
    print(f"  {len(charts)} charts generated")

    pdf = build_pdf(df, summary, charts, date_str)
    print(f"\n[REPORT COMPLETE] → {pdf}\n")
    return pdf


if __name__ == "__main__":
    run_report()
