"""Local-only SVG and styling. Dataset text is escaped at the output boundary."""

from html import escape as esc

STYLE = """<style>
*{box-sizing:border-box}body{margin:0 auto;background:#f3f6f4;color:#153437;font:15px/1.66 system-ui,sans-serif;font-variant-numeric:tabular-nums}main,header>div{max-width:1216px;padding:20px 4%;margin:auto}header{background:#103c3d;color:white;padding:12px 0 19px}header p{color:#c9e0db;margin:5px 0}h1{font-size:clamp(24px,4vw,39px);margin:9px 0}h2{margin:0 0 12px;font-size:23px;letter-spacing:.02em}h3{font-size:17px;margin:0}p{margin:6px 0 14px}section{margin:21px 0 35px;scroll-margin-top:30px}.grid,.metrics{display:grid;gap:14px;grid-template-columns:repeat(2,minmax(0,1fr))}.metrics{grid-template-columns:repeat(4,1fr)}article,details,.wrap,.stat{border:1px solid #d6e1dd;background:white;border-radius:11px}article,details,.stat{padding:16px}article p,.stat{color:#4a6669;font-size:14px}.stat strong{font-size:clamp(20px,3vw,32px);display:block;color:#075954}.wrap{overflow:auto;margin:11px 0 17px;max-height:650px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:13px}th,td{padding:9px 13px;text-align:right}th{color:#426468;background:#e3edea;position:sticky;top:0}tr+tr td{border-top:1px solid #edf1ee}tr:hover td{background:#eff6ef}th:first-child,td:first-child{text-align:left}summary{cursor:pointer;font-weight:bold}nav{display:flex;gap:18px;flex-wrap:wrap;margin-top:18px}nav a{color:#b4f3de;font-weight:600;text-decoration:none}a:hover{text-decoration:underline}svg{display:block;width:100%}svg text{fill:#385353;font:12px system-ui,sans-serif}.warn{border-left:4px solid #c38039;background:#fff6e7;padding:11px 16px}.tag{color:#a44916;font-weight:bold}code{font-size:13px;word-break:break-all}input,select{font:inherit;border:1px solid #aac2c1;padding:6px 10px;border-radius:6px;background:white;color:inherit;margin:4px}details{margin:12px 0}footer{color:#60787b;font-size:13px;padding:10px 0 42px}button{font:inherit;cursor:pointer;background:#07635a;color:white;border:none;border-radius:6px;padding:7px 17px}@media(max-width:760px){.grid{grid-template-columns:1fr}.metrics{grid-template-columns:1fr 1fr}article{padding:12px}}@media print{.wrap{max-height:none}details:not([open]),button,nav,input,select{display:none}article,tr{break-inside:avoid}}
</style>"""
FILTER = """<script>
const rows=Array.from(document.querySelectorAll("#archives tbody tr"));
function update(){
 const query=document.getElementById("query").value.trim().toLowerCase();
 const filter=document.getElementById("filter").value;
 let total=0;
 for(const row of rows){
   row.hidden=!(row.textContent.toLowerCase().includes(query)&&row.cells[2].textContent.includes(filter));
   total+=Number(!row.hidden);
 }
 document.getElementById("counter").textContent=total+" 行";
}
for (const id of ["filter","query"]) document.getElementById(id).addEventListener("input",update);
</script>"""


def plot(rows, key, label, color, sub, conversion=1):
    rows = sorted(rows, key=lambda r: r["inputs_per_call"])
    ys = [r[key] / conversion for r in rows]
    max_y = max(max(ys) * 1.28, 1e-12)
    max_x = rows[-1]["inputs_per_call"]
    parts = []
    for i in range(5):
        y = 178 - i * 36
        parts.append(
            f'<path d="M65 {y}H471" stroke="#dbe5e3"/><text x="56" y="{y + 4}" text-anchor="end">{max_y * i / 4:,.1f}</text>'
        )
    xy = [
        (67 + r["inputs_per_call"] / max_x * 389, 178 - y / max_y * 144)
        for r, y in zip(rows, ys)
    ]
    parts.append(
        f'<polyline points="{" ".join(f"{x},{y}" for x, y in xy)}" fill="none" stroke="{color}" stroke-width="2.8"/>'
    )
    for i, ((x, y), r, v) in enumerate(zip(xy, rows, ys, strict=True)):
        label_y = y - 11
        if i == 1 and abs(y - xy[0][1]) < 20:
            label_y = y + 23
        precision = 2 if abs(v) < 100 else 1
        parts.append(
            f'<g><circle cx="{x}" cy="{y}" r="5" fill="{color}" stroke="white" stroke-width="2"><title>{esc(str(r["case"]))} · {v:.4f}</title></circle><text x="{x}" y="{label_y}" text-anchor="middle" font-weight="bold">{v:.{precision}f}</text><text x="{x}" y="200" text-anchor="middle">{int(r["inputs_per_call"])}</text></g>'
        )
    return f'<article><h3>{label}</h3><p>{sub}</p><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 495 227" role="img" aria-label="{label}">{"".join(parts)}<text x="266" y="221" text-anchor="middle">输入长度</text></svg></article>'
