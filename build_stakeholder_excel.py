import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.chart import BarChart, PieChart, Reference
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.drawing.image import Image as XLImage

OUT = '/home/claude/churn_project'
df = pd.read_csv(f'{OUT}/telecom_churn_cleaned.csv')
metrics = pd.read_csv(f'{OUT}/model_metrics.csv')

wb = Workbook()
FONT = 'Arial'
ACCENT = '2563EB'
NAVY = '1F2937'
header_font = Font(name=FONT, bold=True, color='FFFFFF', size=11)
header_fill = PatternFill('solid', start_color=ACCENT)
title_font = Font(name=FONT, bold=True, size=15, color=NAVY)
thin = Side(style='thin', color='D1D5DB')
border = Border(left=thin, right=thin, top=thin, bottom=thin)

# ---------------- Executive Summary sheet ----------------
summary = wb.active
summary.title = 'Executive Summary'
summary.sheet_view.showGridLines = False

summary['B2'] = 'Customer Churn — Executive Summary'
summary['B2'].font = title_font
summary.merge_cells('B2:F2')

churn_rate = df['Churn'].mean()
total_customers = df.shape[0]
churned = df['Churn'].sum()

kpis = [
    ('Total Customers', total_customers, '#,##0'),
    ('Churned Customers', int(churned), '#,##0'),
    ('Churn Rate', churn_rate, '0.0%'),
    ('Best Model ROC-AUC', metrics['ROC_AUC'].max(), '0.0000'),
]
row = 4
for label, val, fmt in kpis:
    summary.cell(row=row, column=2, value=label).font = Font(name=FONT, bold=True, size=10, color='6B7280')
    c = summary.cell(row=row + 1, column=2, value=val)
    c.font = Font(name=FONT, bold=True, size=18, color=NAVY)
    c.number_format = fmt
    row += 3

summary['B18'] = 'Key Findings'
summary['B18'].font = Font(name=FONT, bold=True, size=12, color=NAVY)
findings = [
    'Month-to-month contract customers churn at a substantially higher rate than one- or two-year contracts.',
    'Customers with tenure under 12 months are the highest-risk segment.',
    'Lack of Online Security and Tech Support add-ons correlates with higher churn.',
    'Electronic check payment method is associated with elevated churn risk.',
    'Random Forest and Logistic Regression both achieve ROC-AUC ~0.78, showing tenure, contract type, and monthly charges are the strongest predictors.'
]
for i, f in enumerate(findings, start=19):
    summary.cell(row=i, column=2, value=f'• {f}').font = Font(name=FONT, size=10)
    summary.merge_cells(f'B{i}:H{i}')

summary.column_dimensions['B'].width = 22
for col in 'CDEFGH':
    summary.column_dimensions[col].width = 12

# ---------------- Model Performance sheet ----------------
perf = wb.create_sheet('Model Performance')
perf['A1'] = 'Model Comparison'
perf['A1'].font = Font(name=FONT, bold=True, size=13, color=NAVY)
for r in dataframe_to_rows(metrics, index=False, header=True):
    perf.append(r)
for c in range(1, 4):
    cell = perf.cell(row=3, column=c)
    cell.font = header_font
    cell.fill = header_fill
    cell.border = border
for r in range(4, 6):
    for c in range(1, 4):
        cell = perf.cell(row=r, column=c)
        cell.border = border
        if c > 1:
            cell.number_format = '0.0000'
perf.column_dimensions['A'].width = 22
perf.column_dimensions['B'].width = 14
perf.column_dimensions['C'].width = 14

chart = BarChart()
chart.title = 'ROC-AUC by Model'
data = Reference(perf, min_col=3, min_row=3, max_row=5)
cats = Reference(perf, min_col=1, min_row=4, max_row=5)
chart.add_data(data, titles_from_data=True)
chart.set_categories(cats)
chart.width, chart.height = 14, 8
perf.add_chart(chart, 'E3')

# ---------------- Churn by Segment sheet ----------------
seg = wb.create_sheet('Churn by Segment')

def write_table(ws, start_row, title, headers, data_rows):
    ws.cell(row=start_row, column=1, value=title).font = Font(name=FONT, bold=True, size=12, color=NAVY)
    hr = start_row + 1
    for j, h in enumerate(headers, start=1):
        cell = ws.cell(row=hr, column=j, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.border = border
    for i, rw in enumerate(data_rows, start=1):
        for j, val in enumerate(rw, start=1):
            cell = ws.cell(row=hr + i, column=j, value=val)
            cell.border = border
            if isinstance(val, float):
                cell.number_format = '0.0%' if j == 2 else '0.00'
    return hr, hr + len(data_rows)

contract_g = df.groupby('Contract')['Churn'].mean().sort_values(ascending=False).reset_index()
c_hdr, c_end = write_table(seg, 1, 'Churn Rate by Contract Type', ['Contract', 'Churn Rate'], contract_g.values.tolist())

internet_g = df.groupby('InternetService')['Churn'].mean().sort_values(ascending=False).reset_index()
i_start = c_end + 3
i_hdr, i_end = write_table(seg, i_start, 'Churn Rate by Internet Service', ['Internet Service', 'Churn Rate'], internet_g.values.tolist())

payment_g = df.groupby('PaymentMethod')['Churn'].mean().sort_values(ascending=False).reset_index()
p_start = i_end + 3
p_hdr, p_end = write_table(seg, p_start, 'Churn Rate by Payment Method', ['Payment Method', 'Churn Rate'], payment_g.values.tolist())

seg.column_dimensions['A'].width = 26
seg.column_dimensions['B'].width = 14

bar = BarChart()
bar.title = 'Churn Rate by Contract Type'
data = Reference(seg, min_col=2, min_row=c_hdr, max_row=c_end)
cats = Reference(seg, min_col=1, min_row=c_hdr + 1, max_row=c_end)
bar.add_data(data, titles_from_data=True)
bar.set_categories(cats)
bar.width, bar.height = 14, 8
seg.add_chart(bar, 'D1')

# ---------------- Raw Data sheet (sample) ----------------
raw = wb.create_sheet('Cleaned Data (sample)')
sample = df.head(500)
for r in dataframe_to_rows(sample, index=False, header=True):
    raw.append(r)
for c in range(1, raw.max_column + 1):
    cell = raw.cell(row=1, column=c)
    cell.font = header_font
    cell.fill = header_fill
    raw.column_dimensions[get_column_letter(c)].width = 14
raw.freeze_panes = 'A2'

wb.save(f'{OUT}/Customer_Churn_Stakeholder_Summary.xlsx')
print('saved')
