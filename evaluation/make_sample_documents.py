"""Creates two of the three test PDFs in frontend/sample_data/.

Both companies are invented. The files exist so quality can be measured on
documents whose every figure is known: a borderless income statement and
balance sheet "in thousands", a ruled segment table, and a term sheet that
belongs to the same (fictional) company as sample_startup_memo.pdf.

    pip install reportlab
    python evaluation/make_sample_documents.py
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parents[1] / "frontend" / "sample_data"
S = getSampleStyleSheet()
BODY = ParagraphStyle("b", parent=S["BodyText"], fontSize=10, leading=14, spaceAfter=8)
H1 = ParagraphStyle("h1", parent=S["Heading1"], fontSize=16, alignment=TA_CENTER)
H2 = ParagraphStyle("h2", parent=S["Heading2"], fontSize=12, spaceBefore=10)
NOTE = ParagraphStyle("n", parent=BODY, fontSize=8, textColor=colors.grey)
UNITS = ParagraphStyle("u", parent=BODY, fontSize=9, spaceAfter=2)


def p(text, style=BODY):
    return Paragraph(text, style)


def plain(rows, widths):  # borderless, the way most filings print statements
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                           ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))
    return t


def ruled(rows, widths):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black), ("FONTSIZE", (0, 0), (-1, -1), 9),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                           ("ALIGN", (1, 0), (-1, -1), "RIGHT")]))
    return t


def build(name, title, story):
    SimpleDocTemplate(str(OUT / name), pagesize=letter, title=title, author="FinanceRAG test data",
                      invariant=1).build(story)


def annual_report():
    w4, w3 = [210, 80, 80, 80], [250, 90, 90]
    build("sample_annual_report.pdf", "Harborline Logistics annual report extract (fictional)", [
        p("Harborline Logistics Holdings, Inc.", H1), p("Annual Report Extract, Fiscal Year 2025", H1),
        p("Fictional company created for software testing. Not a real filing.", NOTE),
        p("1. Business Overview", H2),
        p("Harborline Logistics Holdings, Inc. provides freight brokerage, contract warehousing and last-mile "
          "delivery across 23 states. The fiscal year ends on December 31. At year end the Company operated 41 "
          "facilities and employed 2,140 people, of whom 31% are covered by a collective bargaining agreement "
          "that expires on October 31, 2026."),
        p("The Company's largest customer, Marlow Retail Group, accounted for 18% of FY2025 revenue under a "
          "contract that expires on March 31, 2027. The ten largest customers together accounted for 52% of "
          "revenue."),
        p("2. Results of Operations", H2),
        p("Revenue growth in FY2025 was driven by new warehousing contracts and higher brokerage volumes. Cost of "
          "services grew more slowly than revenue because of better trailer utilization."),
        p("<b>Consolidated Income Statement</b> ($ in thousands)", UNITS),
        plain([["", "FY2025", "FY2024", "FY2023"],
               ["Revenue", "412,600", "365,800", "331,200"],
               ["Cost of services", "301,198", "270,692", "248,400"],
               ["Gross profit", "111,402", "95,108", "82,800"],
               ["Selling, general and administrative", "58,940", "53,210", "49,680"],
               ["Depreciation and amortization", "17,350", "15,600", "14,220"],
               ["Operating income", "35,112", "26,298", "18,900"],
               ["Interest expense", "9,840", "8,120", "7,050"],
               ["Income before tax", "25,272", "18,178", "11,850"],
               ["Income tax expense", "6,318", "4,545", "2,963"],
               ["Net income", "18,954", "13,633", "8,887"]], w4),
        PageBreak(),
        p("3. Segment Information", H2),
        p("The Company reports three segments. Segment results for FY2025 are shown below."),
        p("<b>Segment results, FY2025</b> ($ in thousands)", UNITS),
        ruled([["Segment", "Revenue", "Operating income", "Share of revenue"],
               ["Freight brokerage", "231,056", "12,400", "56%"],
               ["Contract warehousing", "123,780", "19,512", "30%"],
               ["Last-mile delivery", "57,764", "3,200", "14%"],
               ["Total", "412,600", "35,112", "100%"]], [150, 90, 100, 100]),
        Spacer(1, 10),
        p("4. Financial Position", H2),
        p("<b>Consolidated Balance Sheet</b> ($ in thousands)", UNITS),
        plain([["", "Dec 31, 2025", "Dec 31, 2024"],
               ["Cash and cash equivalents", "28,400", "22,150"],
               ["Accounts receivable, net", "61,890", "54,870"],
               ["Other current assets", "9,310", "8,480"],
               ["Total current assets", "99,600", "85,500"],
               ["Property and equipment, net", "142,700", "131,900"],
               ["Goodwill", "48,000", "48,000"],
               ["Total assets", "290,300", "265,400"],
               ["Accounts payable", "38,700", "35,100"],
               ["Current portion of long-term debt", "14,000", "12,000"],
               ["Other current liabilities", "13,700", "12,900"],
               ["Total current liabilities", "66,400", "60,000"],
               ["Long-term debt, net of current portion", "121,000", "126,500"],
               ["Other liabilities", "11,900", "9,800"],
               ["Total liabilities", "199,300", "196,300"],
               ["Shareholders' equity", "91,000", "69,100"]], w3),
        PageBreak(),
        p("5. Liquidity and Debt", H2),
        p("Net cash provided by operating activities was $41.3 million in FY2025, compared with $33.6 million in "
          "FY2024. Capital expenditures were $26.15 million in FY2025, mainly for trailers and warehouse "
          "automation, compared with $21.9 million in FY2024."),
        p("The credit agreement requires a net leverage ratio of no more than 3.50x and an interest coverage ratio "
          "of at least 3.00x. The Company was in compliance with both covenants at December 31, 2025."),
        p("<b>Scheduled debt maturities</b> ($ in thousands)", UNITS),
        ruled([["Year", "Principal due"], ["2026", "14,000"], ["2027", "18,000"], ["2028", "23,000"],
               ["2029", "80,000"], ["Total", "135,000"]], [120, 120]),
        Spacer(1, 10),
        p("6. Legal Proceedings", H2),
        p("In May 2025 a putative wage-and-hour class action was filed on behalf of last-mile drivers alleging "
          "unpaid overtime. The Company has accrued $2.4 million and estimates that the loss could reach "
          "$6.0 million."),
        p("7. Controls and Audit", H2),
        p("The independent auditor, Fenwick &amp; Dale LLP, issued an unqualified opinion on the financial "
          "statements. Management identified a material weakness in user-access controls over the dispatch system "
          "used by the last-mile delivery segment. Remediation is expected to finish by the third quarter of 2026."),
    ])


def term_sheet():
    build("sample_term_sheet.pdf", "Nimbus Robotics Series B term sheet (fictional)", [
        p("Nimbus Robotics, Inc.", H1), p("Series B Preferred Stock: Summary of Proposed Terms", H1),
        p("Fictional company created for software testing. Not an offer of securities.", NOTE),
        p("1. Offering", H2),
        p("The Company will issue Series B Preferred Stock for aggregate proceeds of $25.0 million at a "
          "fully-diluted pre-money valuation of $95.0 million. Cedar Point Growth Partners will lead the round "
          "with a commitment of $15.0 million. Sequoia Peak Ventures intends to invest its full pro rata amount. "
          "The target closing date is September 30, 2026."),
        p("2. Economic Terms", H2),
        p("Liquidation preference: 1.0x, non-participating. Dividends: 6% per year, non-cumulative, payable only "
          "when declared by the Board. Anti-dilution: broad-based weighted average. The available option pool will "
          "be increased to 12% of the post-money fully-diluted capitalization before closing."),
        p("3. Governance", H2),
        p("The Board will have five directors: two elected by the founders, one by the Series A holders, one by the "
          "Series B holders, and one independent director. Approval of a majority of the Preferred Stock is required "
          "to sell the Company, issue senior securities, or incur debt above $2.0 million."),
        p("4. Use of Proceeds", H2),
        p("<b>Planned use of Series B proceeds</b>", UNITS),
        ruled([["Purpose", "Share of proceeds"], ["Engineering and product", "45%"], ["Sales and marketing", "30%"],
               ["Working capital", "15%"], ["Hardware recertification", "10%"]], [200, 120]),
        Spacer(1, 10),
        p("5. Other Terms", H2),
        p("The Company agrees to a no-shop period of 45 days from signing. The Company will pay the lead "
          "investor's legal fees up to $75,000. Only the no-shop and confidentiality provisions are binding."),
    ])


if __name__ == "__main__":
    annual_report()
    term_sheet()
