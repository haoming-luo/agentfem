# equ_chaleurVF2_dirneummixte · 2019 source audit

The executable branch and the stated exact solution differ on one edge.
This observation alone neither certifies nor invalidates a Cast3M executable.
Locations below refer to Cast3M source 66c53ced, not an observed run.

## Data and geometry

- dgibi/equ_chaleurVF2_dirneummixte.dgibi:85–90,150–161,174–191:
  unit square, bottom/right/top/left split 2/3/4/5 times, QUA4 request.
  The random displacements are constructed but not applied; DALLER is commented.
  SURF PLAN is not a prescribed vertex list (notice/surf.notice:41–43).
- Lines 195–201: each explicit refinement goes through quadratic then MACRO.
  sources/kkdom.eso:123–136 calls cmacro and cq2l. For QUA9 the latter
  produces four QUA4 (cq2l.eso:27–28,59–65,139–152).
  Lines 214–218 convert through QUAF and LINE, **not another subdivision**:
  kkdom.eso:164–174; cqf2ln.eso:67–80 retains the original four vertices.
  PENT reconstructs subface traces, not extra solution cells.
- Lines 241–245: only the first bottom and first left segments next to
  the origin are excluded from MIXT. They are reselected at each level.
  The prescribed-temperature and flux patches shrink with refinement.
  Interior vertex positions and element connectivity remain unknown.
- Lines 258–270 and 325–333 give T=exp(−x−y), K=(2+x,x;x,1+y),
  f=(3x+y)T=div(K grad T). The comment in line 37 gives a different K22.

## Signed boundary law

- Lines 279–295: 287 is overwritten by 288. UX and UY are distinct;
  the sum preserves both names (sources/adchpo.eso:264–285).
  PSCA contracts matching named components at each point (pscala.eso:34–41;
  prosca.eso:67–94,113–140,199). NOMC assigns FLUX without rescaling
  (nomcom.eso:43–49). The left temperature is restricted at line 299.
- Lines 301–316: PAR1=1, PAR2=(2+2x,1+x+y)·n, FLUX=0. No T factor is
  needed in PAR2 because it multiplies a solved temperature trace.
  The same coefficient alone is **not** the exact outward QIMP at bottom:
  the specified value is −(1+x), whereas −n·K grad T=−(1+x)exp(−x).
  The neighbouring equ_chaleurVF2_dirneuvfsym.dgibi:285–286 includes the
  exponential explicitly, for a different boundary problem.
- sources/pent.eso:149, norv1.eso:387–419, norv2.eso:533–536,627–634,
  760–799,1008–1048: the 2 in the local QIMP and MIXT terms cancels the
  half determinant in the geometric coefficients. In the outward convention
  the stencil is q=QIMP, or PAR1*q−PAR2*T=FLUX (here FLUX=0).
  norv4.eso:510–513,630–634,843–848,935 averages two vertex contributions.
  The second pass with GRADGEO uses norv5 for the existing weights.
  ylapl1.eso:52–57, ylap22.eso:326,369,388, yla12t.eso:293–303,323–325,
  konre1.eso:159–162: direct replacement by QIMP in the wall flux is
  commented; the recovered flux is multiplied by edge length once.
- At segment midpoint x=b/2 the magnitude of imposed outward flux is
  exp(b/2) times its analytic counterpart: +28.40% for b=1/2 and +13.31%
  for b=1/4. Integrated imposed flux is −b(1+b/2) instead of the exact
  (b+2)exp(−b)−2; excess inward heat is 0.14132665 then 0.03355176.
  This defect shrinks as O(b²); an apparently second-order trend alone
  would not prove consistency with the stated solution.

## Gates and scope

Lines 108–118,382–396,436–448,456–469,475–492,512–524: second correction
infinity norm ≤1e−5; absolute area-weighted RMS against the exact field at
cell centres. Default levels 0 and 1 only. Order based on log(error) versus
log(sqrt(area/count)), truncated after adding 0.5, must equal 2
(notice/enti.notice:31–33); finest error strictly <0.004. The second
correction is not added to the scored temperature. Preserve the original
test and report the analytic-flux variant as an independent diagnostic only.

CEA's [2025 test catalogue](https://www-cast3m.cea.fr/html/doc/Classification_Cas_tests_Cast3M_2025.pdf#page=29)
identifies QUA4. The public example page was not retrievable (HTTP 403);
the live deck, generated grid and output have not been verified. No evidence
justifies compensating the error by changing MPFA signs, changing refinement
levels or relaxing the test.
