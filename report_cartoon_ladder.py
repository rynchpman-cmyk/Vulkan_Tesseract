"""Build the standalone report from the per-resolution diagnostic files."""
import json
from math import sqrt
from run_cartoon_ladder import ROOT

ns = (120, 150, 180, 210, 240)
colors = ['#ab4d22','#bd880e','#21825e','#1874b1','#502788']
frames = list(range(45,126,10))


def read(name):
    return json.loads((ROOT / name).read_text())


def table(headers, rows):
    return ('<table><thead><tr>'+''.join(f'<th>{s}</th>' for s in headers.split('|'))
            +'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{s}</td>' for s in row)
                                            +'</tr>' for row in rows)+'</tbody></table>')


def plot(title, series, lo, hi, fmt):
    xmin = series[0][0][0]
    x = lambda t: 88 + 650*(t-xmin)/(.5-xmin)
    y = lambda v: 243 - 207*(v-lo)/(hi-lo)
    out = f'<h3>{title}</h3><svg viewBox="0 0 768 292" role="img" aria-label="{title}">'
    for i in range(5):
        v = lo+(hi-lo)*i/4
        out += f'<path d="M88 {y(v)}h650" stroke="#dee6eb"/><text x="78" y="{y(v)+4}" text-anchor="end">{v:{fmt}}</text>'
    for t,_ in series[0]:
        out += f'<text x="{x(t)}" y="266" text-anchor="middle">{t:.2f}</text>'
    for n,c,points in zip(ns, colors, series):
        path = ' '.join(f'{x(t)},{y(v)}' for t,v in points)
        out += f'<polyline points="{path}" fill="none" stroke="{c}" stroke-width="2"/>'
        for t,v in points:
            out += f'<circle cx="{x(t)}" cy="{y(v)}" r="3.4" fill="{c}"><title>N={n} · t={t:.3f} · {v:.8g}</title></circle>'
    return out+'<text x="413" y="288" text-anchor="middle">Simulation time</text></svg>'


outer = {n:read(f'{n}/outer.json') for n in ns}
pairs = {n:read(f'{n}/pair.json') for n in ns}
constraints = read('constraints.json')
fields = read('fields.json')
angles = {n:read(f'{n}/angles.json') for n in ns[2:]}
rows, areas, rms = [], [], []
for n in ns:
    first = min(pairs[n], key=int)
    pair = pairs[n][first]
    a,b = pair['outer'],pair['inner']
    assert a['eigenvalue'] > 0 > b['eigenvalue']
    assert not outer[n][str(int(first)-1)]['found']
    assert all(outer[n][str(f)]['found'] for f in frames)
    series = [(f*.004,outer[n][str(f)]['area']) for f in frames]
    if areas:
        rms.append(sqrt(sum((p[1]-q[1])**2 for p,q in zip(areas[-1],series))/len(series)))
    areas.append(series)
    rows.append([n, f"{a['t']-.004:.3f}", f"{a['t']:.3f}", f"{a['cells']:.1f}",
                 f"{a['eigenvalue']:+.5f}",f"{b['eigenvalue']:+.5f}",f"{series[-1][1]:.5f}"])
legend = ''.join(f'<b style="color:{c}">● N={n}</b> ' for n,c in zip(ns,colors))
html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Common horizon | Resolution study</title>
<style>body{max-width:900px;margin:40px auto;padding:0 18px;color:#182d3a;font:16px/1.55 system-ui}
h1{font-size:clamp(28px,5vw,44px);line-height:1.1}h2{border-top:1px solid #bdcdd5;padding-top:18px;margin-top:36px}
header{color:#216e6c;letter-spacing:.15em;font-weight:700;font-size:13px}aside{padding:14px 20px;border-left:4px solid #b96c1e;background:#fff5e6}
table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;width:100%;display:block;overflow:auto}td,th{padding:8px 12px;text-align:right;border-bottom:1px solid #dde6ec;white-space:nowrap}th{background:#edf4f7}
b{margin-right:12px}svg{width:100%;font:13px system-ui;fill:#415967}section{break-inside:avoid}code{overflow-wrap:anywhere}</style>
<header>VULKAN TESSERACT &nbsp; / &nbsp; CCZ4 VACUUM</header>
<h1>Common horizon formation across five grids</h1>
<aside>The outer area settles under refinement. The first well-resolved paired detections on the three finest grids fall at t = 0.148–0.152. Evolved constraints still fail a convergence check.</aside>
<h2>When the two branches appear</h2>
<p>Working backward from t = 0.5, the tracker solved for an outer surface with positive principal stability eigenvalue. A separate search found an inner surface with negative eigenvalue. A failed solve on the preceding slice cannot prove absence. Times below describe numerical detections at a spacing of 0.004.</p>"""
html += table('N|Prior miss|First pair|Outer cells/r|Outer λ|Inner λ|Area at 0.5',rows)
html += """<p>N=120 falls below 16 cells per mean radius at onset. At N=180 the first two eigenvalues lie inside the ±0.005 uncertainty band. Both signs clear it at t=0.152. N=150, 210 and 240 clear both tests on their first detected pairs.</p>
<h2>How the outer area changes</h2>""" + legend
html += plot('Common outer surface area',areas,48.98,49.14,'.2f')
html += table('Adjacent grids|RMS area difference',[[f'{a} → {b}',f'{v:.6f}'] for a,b,v in zip(ns,ns[1:],rms)])
html += """<p>The RMS uses nine equal-time slices. The endpoint spread over N=180, 210 and 240 is 0.00311, or 0.0063%. The grid ratios vary, and the eigenvalue and radius differences are nonmonotonic. These results do not establish a formal convergence order.</p>
<h3>Angular sensitivity</h3><p>Raising the maximum even degree from 16 to 20 also increases the angular quadrature from 64 × 32 to 80 × 40. All three fine grids retain an outer root at t=0.152.</p>"""
html += table('N|Area ℓ=16 at 0.18|Area ℓ=20 at 0.18|λ ℓ=20 at 0.152',
    [[n, f"{outer[n]['45']['area']:.6f}",f"{angles[n][0]['area']:.6f}",f"{angles[n][1]['eigenvalue']:.5f}"] for n in ns[2:]])
html += '<h2>Constraint error grows on fine grids</h2>'+legend
for k,title,hi in [('H','Hamiltonian L2',.010),('M','Momentum L2',.0024)]:
    html += plot(title,[[(v['t'],v[k]) for v in constraints if v['n']==n] for n in ns],0,hi,'.4f')
html += """<p>The initial Hamiltonian error decreases, but evolved values grow again with refinement. At t=0.5 the lapse and W agree more closely with N=240 as the grid is refined. The combined error across all components does not.</p>"""
html += table('N|Lapse RMS|W RMS|31-field RMS',[[v['n']]+[f"{v[k]:.3e}" for k in ['lapse','W','all_rms']] for v in fields if v['t']==.5])
html += """<h2>Measurement details</h2>
<p>Equal masses, separation 0.78, domain length 3, FD4, CFL 0.04, v2 radiative closure. The five Vulkan processes ran serially. The search used centered Cartesian subvolumes at native spacing with six-point radial reconstruction, the Cartesian FD4 connection, trilinear surface sampling, even axisymmetric modes and a spectral residual tolerance of 10⁻⁷. Seeds followed the outer branch backward. Reflecting the coefficients about the previous residual minimum seeded the inner branch. The detection threshold is tighter than the production 5 × 10⁻⁴.</p>
<p>Constraint norms use a centered ten-row slab, the two central y planes and cylindrical volume weights. The fixed region has ρ &lt; 0.7, |z| &lt; 1 and distance ≥ 0.20 from either initial puncture. These local norms differ from the standard full observer mask. Field comparisons use common meridional points with ρ ≥ 0.08 in that region and six-point interpolation along each dimension. N=240 is a numerical reference.</p>
<p>Independent full 3D measurements through formation remain outstanding. Keep the solver experimental.</p></html>"""
(ROOT/"report.html").write_text(html,encoding="utf-8")
(ROOT/"measurements.json").write_text(json.dumps(dict(outer=outer,pairs=pairs,angles=angles,
    fields=fields,constraints=constraints,area_rms=rms),indent=2,allow_nan=False))
