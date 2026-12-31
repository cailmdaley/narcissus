"""Build self-contained tapestry.html in Calum's ink-on-paper editorial style."""

from __future__ import annotations

import base64
from pathlib import Path

WORK = Path("/mnt/calum/work/morphology_ia_work")
FIBER_DIR = Path("/home/calum/pando/.felt/ocarina/coordinator-lensing/blue-discs-and-red-spheroids-align-in-narcissus")


def b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build():
    f1 = b64(WORK / "fig1_lsx_recovery.png")
    f2 = b64(WORK / "fig2_unions_3x2pt.png")
    f3 = b64(WORK / "fig3_small_box_fnl.png")

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blue discs and red spheroids now align in Narcissus</title>
<style>
  :root {{
    --paper: #fbfaf7;
    --ink: #1d2733;
    --quiet: #6b675f;
    --accent: #8b4a2a;
    --rule: rgba(29, 39, 51, 0.16);
    --text: "DM Sans", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Helvetica, Arial, sans-serif;
    --measure: 42rem;
    --page: 64rem;
    --pad: clamp(1.25rem, 4vw, 3rem);
  }}
  * {{ box-sizing: border-box; }}
  html {{ -webkit-text-size-adjust: 100%; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--text);
    font-size: 1.0625rem;
    line-height: 1.65;
  }}
  main.page {{
    max-width: var(--page);
    margin: 0 auto;
    padding: clamp(2rem, 5vw, 4rem) var(--pad) 5rem;
  }}
  .page > p, .page > ul, .page > ol, .page > h1, .page > h3, .page > blockquote, .meta {{
    max-width: var(--measure);
  }}
  .meta {{
    font-size: 0.875rem;
    color: var(--quiet);
    margin: 0 0 1.25rem;
    letter-spacing: 0.01em;
  }}
  h1 {{
    margin: 0 0 1.25rem;
    font-weight: 600;
    font-size: clamp(1.85rem, 4vw, 2.55rem);
    line-height: 1.15;
    letter-spacing: -0.02em;
    text-wrap: balance;
  }}
  h2 {{
    margin: 3.5rem 0 1.25rem;
    padding-top: 1rem;
    border-top: 1px solid var(--rule);
    font-weight: 500;
    font-size: 0.8125rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--quiet);
  }}
  p {{ margin: 0 0 1.1rem; }}
  .lede {{
    font-size: 1.1875rem;
    line-height: 1.55;
    margin-bottom: 1.75rem;
  }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.9em;
  }}
  figure {{
    margin: 2.25rem 0 2.5rem;
  }}
  figure img {{
    display: block;
    width: 100%;
    height: auto;
    background: #fff;
    cursor: zoom-in;
  }}
  figcaption {{
    margin-top: 0.7rem;
    max-width: var(--measure);
    font-size: 0.875rem;
    line-height: 1.55;
    color: var(--quiet);
  }}
  table {{
    border-collapse: collapse;
    margin: 1.25rem 0;
    font-size: 0.9rem;
    max-width: var(--measure);
    width: 100%;
  }}
  th, td {{
    text-align: left;
    padding: 0.45rem 0.75rem 0.45rem 0;
    border-bottom: 1px solid var(--rule);
    vertical-align: top;
  }}
  th {{ font-weight: 600; color: var(--quiet); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; }}
  details.tech-notes {{
    margin-top: 3.75rem;
    padding-top: 1rem;
    border-top: 1px solid var(--rule);
    max-width: var(--measure);
    color: var(--quiet);
    font-size: 0.9375rem;
  }}
  details.tech-notes summary {{
    cursor: pointer;
    font-weight: 500;
    color: var(--ink);
    list-style: none;
  }}
  details.tech-notes summary::before {{ content: "+ "; color: var(--accent); }}
  details.tech-notes[open] summary::before {{ content: "− "; }}
  details.tech-notes > div {{ margin-top: 1rem; }}

  #lb {{
    position: fixed; inset: 0; z-index: 50;
    background: rgba(10, 12, 16, 0.92);
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 10px; padding: max(16px, env(safe-area-inset-top, 0px)) 16px 16px;
    cursor: zoom-out;
  }}
  #lb[hidden] {{ display: none; }}
  #lb img {{ max-width: 100%; max-height: 85vh; object-fit: contain; background: #fff; border-radius: 4px; }}
  #lb p {{ color: #dde3ec; max-width: 90ch; font-size: 0.9rem; margin: 0; line-height: 1.5; }}
  #lb button {{
    position: absolute; top: max(10px, env(safe-area-inset-top, 0px)); right: 14px;
    font-size: 28px; background: none; border: 0; color: #fff; cursor: pointer;
  }}
</style>
</head>
<body>
<main class="page">
  <p class="meta">Narcissus &middot; Intrinsic Alignments &amp; Spin-2 f<sub>NL</sub> &middot; 31 December 2026</p>
  <h1>Blue discs align through their spin and red spheroids along the tide in Narcissus, and UNIONS&rsquo;s headline S<sub>8</sub> stays inside 0.04&sigma;</h1>
  <p class="lede">
    Narcissus now carries morphology- and colour-dependent intrinsic alignments on branch <code>calum/morphology-alignments</code>:
    red spheroids stretch along the 3D tidal field with LSx&rsquo;s flat-then-steep stellar-mass curve, while discs align through
    their 3D spin vector and cross smoothly from radial to tangential at 4.6 kpc. Measured in simulated catalogues as LSx was,
    both signals come back across type, scale, and redshift while random orientations return zero. Propagated into UNIONS&rsquo;s
    four source bins, Calum&rsquo;s headline alignment model (one free linear amplitude per bin, free b<sub>TA</sub>, A<sub>2</sub> = 0)
    shifts S<sub>8</sub> by &minus;0.037&sigma; &mdash; well inside 0.1&sigma; unless blue discs carry an unmeasured quadratic
    torquing term above |A<sub>2</sub><sup>blue</sup>| &approx; 0.12.
  </p>

  <h2>Two mechanisms, one oracle-and-emulator pair</h2>
  <p>
    Real galaxies do not share one alignment law. In LSx (arXiv:2611.26593) and our Pando size&ndash;mass findings, red spheroids
    align radially along the tidal stretching axis with A<sub>1</sub> &approx; 3 up to log(M<sub>*</sub>/M<sub>&odot;</sub>) &approx; 11.2
    before climbing steeply to +16&ndash;18 at 11.8, whereas star-forming discs align through their angular momentum and turn smoothly
    from radial below 4.6 kpc to tangential above it (a crossing also reproduced in TNG300-1 and FLAMINGO L1_m8).
  </p>
  <p>
    Following Narcissus&rsquo;s design, <code>narcissus.galaxies.morphology_alignments</code> implements both an exact 3D physical
    oracle and a fast differentiable evaluator. The oracle deforms an isotropic unit vector on the sphere by the local 3D traceless
    tidal tensor &mdash; aligning a prolate spheroid&rsquo;s major axis along the stretching eigenvector and an oblate disc&rsquo;s
    spin vector so its projected major axis lies perpendicular to the spin &mdash; then projects each galaxy onto the local
    east&ndash;north sky frame. Analytic spherical quadrature ties the 3D coupling directly to CCL&rsquo;s C<sub>1</sub>(z) via
    &plusmn;(3/4) K(q<sub>0</sub>), so the fast deterministic <code>morphology_intrinsic_shear</code> matches the 3D oracle&rsquo;s
    mean to better than 1% in the linear regime while remaining rejection-free and differentiable in JAX.
  </p>

  <figure>
    <img src="{f1}" alt="LSx-style w_g+ recovery across galaxy types, scales, and redshifts">
    <figcaption>
      LSx-style projected correlation w<sub>g+</sub>(r<sub>p</sub>) (&Pi;<sub>max</sub> = 60 Mpc, four 420 Mpc Narcissus boxes per
      redshift slice). Left: at z = 0.28, massive and low-mass red spheroids (radial, positive), small blue discs (radial), large blue
      discs (tangential, negative), and random orientations (zero) all track the finite-&Pi;<sub>max</sub> linear theory curves.
      Right: recovered vs. input A<sub>1</sub> across z = 0.13, 0.28, and 0.45. At A<sub>1</sub> = 13.1, unit-sphere normalisation
      in the 3D oracle saturates by &minus;5.1% (12.4 vs. 13.1), while all amplitudes below A<sub>1</sub> &approx; 6 agree to 1&ndash;2%.
    </figcaption>
  </figure>

  <h2>What UNIONS&rsquo;s source bins see, and whether S<sub>8</sub> moves</h2>
  <p>
    Integrating the LSx-calibrated law over UNIONS v2.0.1&rsquo;s four tomographic bins (red fractions 15%, 21%, 12%, 10% and median
    blue sizes walking from 3.3 to 5.3 kpc across the 4.6 kpc crossing) predicts a steeply falling linear alignment:
    A<sub>1</sub><sup>eff</sup> = +1.18, +0.82, +0.28, &minus;0.04, with a bin-varying density weighting whose leverage-weighted
    average is b<sub>TA</sub> = +0.25. Nonlinear projection of 3D spins on the sphere generates almost no quadratic term on its own
    (A<sub>2</sub><sup>oracle</sup> = &minus;0.0005).
  </p>
  <p>
    On strictly blinded noiseless UNIONS 3&times;2pt vectors, Calum&rsquo;s headline choice &mdash; one free linear amplitude per bin,
    free global b<sub>TA</sub>, and A<sub>2</sub> = 0 &mdash; holds S<sub>8</sub> to &minus;0.037&sigma; even when the true vector
    carries the exact bin-varying red/blue density weighting (A<sub>1&delta;</sub> = +0.07, +0.44, +0.34, +0.41), and 0.000&sigma;
    for the oracle&rsquo;s emergent A<sub>2</sub>. The threshold of 0.1&sigma; is crossed only if faint high-redshift blue discs
    carry a genuine quadratic tidal-torquing amplitude unprobed by SPHEREx: A<sub>2</sub><sup>blue</sup> = &minus;0.30
    (A<sub>2</sub><sup>eff</sup> = &minus;0.26) shifts S<sub>8</sub> by +0.259&sigma; while leaving &Delta;&chi;<sup>2</sup> = 0.07
    invisible in goodness of fit, and A<sub>2</sub><sup>blue</sup> = &minus;0.60 shifts S<sub>8</sub> by +0.641&sigma;.
  </p>

  <figure>
    <img src="{f2}" alt="UNIONS source-bin alignment mix and noiseless 3x2pt S8 bias">
    <figcaption>
      Left: effective linear alignment across UNIONS v2.0.1&rsquo;s four source bins as blue discs cross 4.6 kpc while red galaxies
      stay radial near A<sub>1</sub> &approx; +2.7. Right: noiseless S<sub>8</sub> shift under Calum&rsquo;s headline model
      (A<sub>2</sub> = 0, amber) vs. full TATT (free A<sub>2</sub>, &eta;<sub>2</sub>, teal). The LSx-calibrated morphology mix
      with exact bin-varying b<sub>TA</sub> sits at &minus;0.037&sigma;, inside the &plusmn;0.1&sigma; line; only an unmeasured
      quadratic torquing term above |A<sub>2</sub><sup>blue</sup>| &approx; 0.12 pushes the headline past 0.1&sigma;.
    </figcaption>
  </figure>

  <h2>Early-universe spin-2 f<sub>NL</sub> responses on a small box</h2>
  <p>
    Measuring spin-2 primordial non-Gaussianity from aligned galaxies is limited by two unsimulated galaxy responses: how shapes
    (R<sub>P</sub>) and counts (R<sub>c</sub>) respond to an anisotropic initial power spectrum
    P<sub>init</sub>(<strong>k</strong>) = [1 + &alpha;(k<sub>z</sub><sup>2</sup>/k<sup>2</sup> &minus; 1/3)] P(k).
    We added <code>nbody.anisotropic_linear_field</code> right beside <code>linear_field</code> &mdash; requiring zero changes to
    the gravity solver because the background remains isotropic FLRW &mdash; and ran six matched-seed 64<sup>3</sup> PM boxes
    (160 Mpc, &sim;426 SO200m haloes per box).
  </p>
  <p>
    Even on this tiny volume, the matched-seed halo shape response comes through cleanly at &minus;7.8&sigma;
    (R<sub>P</sub> = &minus;0.0303 &plusmn; 0.0039): boosting initial power along k<sub>z</sub> compresses peaks along z, giving
    I<sub>p</sub> &lt; 0 as required. By rotational invariance (Tr &alpha;<sub>ij</sub> = 0), the linear halo count response must
    vanish, and it does (&minus;0.006 &plusmn; 0.025). Halo spin is noise-dominated on 426 haloes
    (R<sub>P</sub><sup>disc</sup> = +0.018 &plusmn; 0.009).
  </p>
  <p>
    What a real measurement needs is clear. Our four-corner (&plusmn;&alpha;, &plusmn;&epsilon;) dry-run confirmed that a post-hoc
    kinematic displacement stretch produces a trivial geometric b<sub>K</sub> &approx; &minus;1 (&minus;0.894 &plusmn; 0.033 here)
    rather than dynamical tidal collapse, and our earlier Pando pilot showed that even dynamical pure-PM comoving grids suffer an
    anisotropic softening bias that inflates |b<sub>K</sub>| by 2&ndash;8&times;. Settling &Psi; = 6 R<sub>P</sub>/b<sub>K</sub>
    and the dynamical mixed count response R<sub>c</sub> therefore requires isotropic-softening TreePM (Gadget-4/SWIFT,
    1024<sup>3</sup> in 500 Mpc/h, 30&ndash;98k core-hr on Nibi once it reopens around 5 January; template script saved in
    <code>analyses/morphology_alignments/nibi_treepm_fnl_plan.sh</code>), and hydrodynamical discs (2.2&ndash;6.8M core-hr) gated
    on reproducing tangential alignment first.
  </p>

  <figure>
    <img src="{f3}" alt="Small-box spin-2 f_NL shape and count responses across 6 matched seeds">
    <figcaption>
      Matched-seed small-box (64<sup>3</sup>, 160 Mpc) spin-2 f<sub>NL</sub> responses. Left: spherical-aperture halo shape
      response R<sub>P</sub> is negative in all six seeds (&minus;0.0303 &plusmn; 0.0039, &minus;7.8&sigma;), while halo spin
      (R<sub>P</sub><sup>disc</sup> = +0.018 &plusmn; 0.009) is still noise-dominated. Right: linear count response passes its
      symmetry null (&minus;0.006 &plusmn; 0.025), alongside the kinematic four-corner estimator dry-run (not a dynamical R<sub>c</sub>).
    </figcaption>
  </figure>

  <h2>Why we trust the result, and what we did not check</h2>
  <p>
    An independent fresh-context reviewer (Gemini Neon) checked every pillar with separate code. Brute-force 64&times;64 spherical
    quadrature verified the &plusmn;(3/4) K(q<sub>0</sub>) projection factors to 10<sup>&minus;6</sup>, and independent
    2000&times;1000 Hankel quadrature confirmed the w<sub>g+</sub>(r<sub>p</sub>) normalisation to 0.2&ndash;0.7%. Two real
    limitations surfaced and are folded in above: at extreme amplitudes (A<sub>1</sub> = 13.1), unit-sphere normalisation in the
    3D spheroid oracle saturates by &minus;5.1% (and 11% of cells cross the linear eigenvalue-flip regime at &sigma;<sub>s</sub> = 1.2),
    and the innermost two r<sub>p</sub> bins (6.6 and 9.3 Mpc) show &plusmn;14% grid-cell discretization against continuum Hankel
    theory (vanishing against the box template and below 3% for r<sub>p</sub> &ge; 14 Mpc). For UNIONS, the reviewer injected
    bin-varying A<sub>1&delta;</sub> directly into TATT and confirmed &Delta;S<sub>8</sub> = &minus;0.037&sigma;. We did not run
    real-space UNIONS fits or full MCMC chains here (citing Cail&rsquo;s <code>intrinsic-alignment-review</code> for non-Gaussian
    and real-space parity), and no real UNIONS or LSx data vector was opened.
  </p>

  <details class="tech-notes">
    <summary>Technical notes &amp; checks</summary>
    <div>
      <p><strong>Code &amp; branch:</strong> <code>calum/morphology-alignments</code> on <code>cailmdaley/narcissus</code>
      (branched from <code>calum/whole-forward-model</code>, pushed, unmerged). Core modules:
      <code>src/narcissus/galaxies/morphology_alignments.py</code>, <code>nbody.anisotropic_linear_field</code>,
      <code>tests/test_morphology_alignments.py</code> (6/6 passing; 12/12 existing <code>test_halo_alignments.py</code> passing).</p>

      <table>
        <thead><tr><th>LSx recovery subsample</th><th>A<sub>1,in</sub></th><th>Fast</th><th>3D oracle (z=0.28)</th><th>Analytic (z=0.28)</th></tr></thead>
        <tbody>
          <tr><td>Red spheroid (log M<sub>*</sub>=10.9)</td><td>+3.02</td><td>+3.02</td><td>+3.11 &plusmn; 0.03</td><td>+3.11 &plusmn; 0.04</td></tr>
          <tr><td>Red spheroid (log M<sub>*</sub>=11.4)</td><td>+5.50</td><td>+5.50</td><td>+5.56 &plusmn; 0.03</td><td>+5.57 &plusmn; 0.05</td></tr>
          <tr><td>Red spheroid (log M<sub>*</sub>=11.7)</td><td>+13.09</td><td>+13.09</td><td>+12.48 &plusmn; 0.04 (&minus;5.1% sat.)</td><td>+12.49 &plusmn; 0.08</td></tr>
          <tr><td>Small blue disc (R<sub>e</sub>=2.8 kpc)</td><td>+1.47</td><td>+1.47</td><td>+1.38 &plusmn; 0.08</td><td>+1.38 &plusmn; 0.09</td></tr>
          <tr><td>Large blue disc (R<sub>e</sub>=9.0 kpc)</td><td>&minus;1.99</td><td>&minus;1.99</td><td>&minus;2.08 &plusmn; 0.08</td><td>&minus;2.09 &plusmn; 0.09</td></tr>
          <tr><td>Random-orientation null</td><td>0.00</td><td>0.00</td><td>+0.09 &plusmn; 0.16</td><td>+0.08 &plusmn; 0.16</td></tr>
        </tbody>
      </table>

      <table>
        <thead><tr><th>UNIONS 3&times;2pt noiseless truth</th><th>Headline M5 (A<sub>2</sub>=0) &Delta;S<sub>8</sub></th><th>&sigma;(S<sub>8</sub>)</th><th>&Delta;&chi;<sup>2</sup></th><th>Full TATT M4 &Delta;S<sub>8</sub></th></tr></thead>
        <tbody>
          <tr><td>LSx mix, bin-varying b<sub>TA</sub> (audited)</td><td>&minus;0.037&sigma;</td><td>0.0213</td><td>0.038</td><td>&minus;0.037&sigma;</td></tr>
          <tr><td>LSx mix + 3D oracle (A<sub>2</sub>=&minus;0.0005)</td><td>+0.000&sigma;</td><td>0.0220</td><td>0.000</td><td>+0.000&sigma;</td></tr>
          <tr><td>LSx mix + modest blue TTT (A<sub>2</sub><sup>eff</sup>=&minus;0.26)</td><td>+0.259&sigma;</td><td>0.0215</td><td>0.072</td><td>+0.000&sigma; (A<sub>2</sub>=&minus;0.26&plusmn;0.70)</td></tr>
          <tr><td>LSx mix + strong blue TTT (A<sub>2</sub><sup>eff</sup>=&minus;0.51)</td><td>+0.641&sigma;</td><td>0.0204</td><td>0.399</td><td>+0.000&sigma; (A<sub>2</sub>=&minus;0.51&plusmn;0.60)</td></tr>
        </tbody>
      </table>

      <p><strong>Independent audit:</strong> Gemini Neon subagent with separate scripts
      (<code>/mnt/calum/work/morphology_ia_work/audit_check.py</code>, <code>audit_unions_check.py</code>).
      Verified 3D projection factors, w<sub>g+</sub> signs &amp; Hankel transform, UNIONS bin-varying b<sub>TA</sub> MAP shift,
      and caught the geometric &minus;1 stretch artifact in the kinematic &epsilon;<sub>tide</sub> dry-run (reframed above).</p>
    </div>
  </details>
</main>

<div id="lb" hidden role="dialog" aria-modal="true">
  <button aria-label="Close">&times;</button>
  <img alt="">
  <p></p>
</div>
<script>
(() => {{
  const lb = document.getElementById('lb'), im = lb.querySelector('img'), cap = lb.querySelector('p');
  const open = i => {{
    im.src = i.currentSrc || i.src; im.alt = i.alt;
    cap.textContent = i.closest('figure')?.querySelector('figcaption')?.textContent || '';
    lb.hidden = false; lb.querySelector('button').focus();
  }};
  document.querySelectorAll('figure img').forEach(i => {{
    i.tabIndex = 0;
    i.addEventListener('click', () => open(i));
    i.addEventListener('keydown', e => {{ if (e.key === 'Enter') {{ e.preventDefault(); open(i); }} }});
  }});
  lb.addEventListener('click', () => lb.hidden = true);
  addEventListener('keydown', e => {{ if (e.key === 'Escape') lb.hidden = true; }});
}})();
</script>
</body>
</html>
"""
    out = FIBER_DIR / "tapestry.html"
    out.write_text(html)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build()
