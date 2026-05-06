"""backend/report.py — professional PDF / Excel / Markdown report generator"""
import io
import pandas as pd
from datetime import datetime


def generate_pdf_report(df: pd.DataFrame, summary: dict,
                        report_type: str, export_format: str):
    """Generate report in specified format. Returns (bytes, filename, mime)."""
    ts = datetime.now().strftime("%d%b%Y_%H%M")

    if export_format == "Excel":
        return _excel_report(df, summary, report_type, ts)
    elif export_format == "PDF":
        return _pdf_report(df, summary, report_type, ts)
    else:
        return _markdown_report(df, summary, report_type, ts)


# ── Excel ──────────────────────────────────────────────────────────────
def _excel_report(df, summary, report_type, ts):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        # Summary sheet
        summary_df = pd.DataFrame([
            ["Report Type",   report_type],
            ["Industry",      summary.get("industry","")],
            ["Store",         summary.get("store","")],
            ["Date From",     summary.get("date_from","")],
            ["Date To",       summary.get("date_to","")],
            ["Total Sales",   f'{summary.get("total_sales",0):,}'],
            ["Avg Daily",     f'{summary.get("avg_daily",0):,.0f}'],
            ["Top Product",   summary.get("top_product","")],
            ["Generated",     datetime.now().strftime("%d %b %Y %H:%M")],
        ], columns=["Metric","Value"])
        summary_df.to_excel(writer, sheet_name="Summary", index=False)

        # Raw data
        df.to_excel(writer, sheet_name="Sales Data", index=False)

        # Product breakdown
        if not df.empty:
            prod = df.groupby("Product")["Sales"].agg(["sum","mean","max","min"]).reset_index()
            prod.columns = ["Product","Total","Average","Max","Min"]
            prod.to_excel(writer, sheet_name="Product Analysis", index=False)

        # Alerts
        alerts_data = summary.get("alerts",[])
        if alerts_data:
            alerts_df = pd.DataFrame(alerts_data)
            alerts_df.to_excel(writer, sheet_name="Alerts", index=False)

    buf.seek(0)
    return buf.getvalue(), f"SupplyIQ_{report_type.replace(' ','_')}_{ts}.xlsx", \
           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


# ── PDF (HTML-based fallback since reportlab may not be installed) ──────
def _pdf_report(df, summary, report_type, ts):
    """Try reportlab; if unavailable fall back to HTML that browsers can print."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4,
                                leftMargin=2*cm, rightMargin=2*cm,
                                topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()
        story  = []

        # Title
        title_style = ParagraphStyle("title", parent=styles["Title"],
                                     fontSize=22, textColor=colors.HexColor("#7c3aed"))
        story.append(Paragraph("🔮 SupplyIQ — Supply Chain Intelligence", title_style))
        story.append(Paragraph(f"<b>{report_type}</b>", styles["Heading2"]))
        story.append(Spacer(1, 0.5*cm))

        # Summary table
        table_data = [["Metric","Value"]] + [
            [k, str(v)] for k, v in {
                "Store":       summary.get("store",""),
                "Industry":    summary.get("industry",""),
                "Date Range":  f'{summary.get("date_from","")} → {summary.get("date_to","")}',
                "Total Sales": f'{summary.get("total_sales",0):,}',
                "Avg Daily":   f'{summary.get("avg_daily",0):,.0f}',
                "Top Product": summary.get("top_product",""),
            }.items()
        ]
        t = Table(table_data, colWidths=[6*cm, 10*cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0),(-1,0), colors.HexColor("#0e1120")),
            ("TEXTCOLOR",  (0,0),(-1,0), colors.white),
            ("FONTSIZE",   (0,0),(-1,-1), 10),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f8fafc"),colors.white]),
            ("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#e2e8f0")),
        ]))
        story.append(t)
        story.append(Spacer(1, 0.5*cm))

        # Alerts
        if summary.get("alerts"):
            story.append(Paragraph("⚠️ Active Alerts", styles["Heading3"]))
            for a in summary["alerts"]:
                story.append(Paragraph(f"• {a['message']}", styles["Normal"]))
            story.append(Spacer(1, 0.3*cm))

        # Product table
        if not df.empty:
            story.append(Paragraph("📦 Product Performance", styles["Heading3"]))
            prod = df.groupby("Product")["Sales"].agg(["sum","mean"]).reset_index()
            prod.columns = ["Product","Total Sales","Avg Daily"]
            data = [list(prod.columns)] + prod.round(0).astype(str).values.tolist()
            pt = Table(data)
            pt.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#7c3aed")),
                ("TEXTCOLOR",(0,0),(-1,0),colors.white),
                ("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#e2e8f0")),
            ]))
            story.append(pt)

        story.append(Spacer(1, 1*cm))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%d %b %Y %H:%M')} | SupplyIQ v2.0",
                               styles["Normal"]))
        doc.build(story)
        buf.seek(0)
        return buf.getvalue(), f"SupplyIQ_{report_type.replace(' ','_')}_{ts}.pdf", "application/pdf"

    except ImportError:
        # Fall back to HTML styled for printing
        html = _html_report_content(df, summary, report_type)
        return html.encode("utf-8"), f"SupplyIQ_{report_type.replace(' ','_')}_{ts}.html", "text/html"


def _html_report_content(df, summary, report_type):
    prod_rows = ""
    if not df.empty:
        for product, grp in df.groupby("Product"):
            prod_rows += f"<tr><td>{product}</td><td>{grp['Sales'].sum():,.0f}</td><td>{grp['Sales'].mean():,.0f}</td></tr>\n"

    return f"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8">
<title>SupplyIQ Report</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; margin: 40px; color: #1e293b; }}
  h1 {{ color: #7c3aed; }} h2 {{ color: #0f172a; border-bottom: 2px solid #7c3aed; padding-bottom: 8px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
  th {{ background: #7c3aed; color: white; padding: 10px; text-align: left; }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  .badge {{ background: #fee2e2; color: #ef4444; padding: 4px 10px; border-radius: 20px; font-size: .8rem; }}
</style>
</head><body>
<h1>🔮 SupplyIQ — {report_type}</h1>
<p><b>Generated:</b> {datetime.now().strftime('%d %b %Y %H:%M')}</p>
<h2>Summary</h2>
<table>
  <tr><th>Metric</th><th>Value</th></tr>
  <tr><td>Store</td><td>{summary.get('store','')}</td></tr>
  <tr><td>Industry</td><td>{summary.get('industry','')}</td></tr>
  <tr><td>Date Range</td><td>{summary.get('date_from','')} → {summary.get('date_to','')}</td></tr>
  <tr><td>Total Sales</td><td>{summary.get('total_sales',0):,}</td></tr>
  <tr><td>Top Product</td><td>{summary.get('top_product','')}</td></tr>
</table>
<h2>Product Performance</h2>
<table>
  <tr><th>Product</th><th>Total Sales</th><th>Avg Daily</th></tr>
  {prod_rows}
</table>
<p style="color:#94a3b8;font-size:.85rem">SupplyIQ v2.0 · AI Supply Chain Intelligence Platform</p>
</body></html>"""


# ── Markdown ────────────────────────────────────────────────────────────
def _markdown_report(df, summary, report_type, ts):
    lines = [
        f"# 🔮 SupplyIQ — {report_type}",
        f"**Generated:** {datetime.now().strftime('%d %b %Y %H:%M')}",
        "",
        "## Summary",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Store | {summary.get('store','')} |",
        f"| Industry | {summary.get('industry','')} |",
        f"| Date Range | {summary.get('date_from','')} → {summary.get('date_to','')} |",
        f"| Total Sales | {summary.get('total_sales',0):,} |",
        f"| Avg Daily | {summary.get('avg_daily',0):,.0f} |",
        f"| Top Product | {summary.get('top_product','')} |",
        "",
    ]
    if not df.empty:
        lines += ["## Product Performance", "| Product | Total | Average |", "|---------|-------|---------|"]
        for product, grp in df.groupby("Product"):
            lines.append(f"| {product} | {grp['Sales'].sum():,.0f} | {grp['Sales'].mean():,.0f} |")

    alerts = summary.get("alerts",[])
    if alerts:
        lines += ["", "## ⚠️ Active Alerts"]
        for a in alerts:
            lines.append(f"- [{a['level'].upper()}] {a['message']}")

    content = "\n".join(lines)
    return content.encode("utf-8"), f"SupplyIQ_Report_{ts}.md", "text/markdown"
