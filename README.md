# Secant Dimensions of Non-Maximal Complex Isotropic and Orthogonal Grassmannians

Qian Peng and Peiwei Wu  
December 31, 2026

Qian Peng is the corresponding author. Contact [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au).

[Repository](https://github.com/zxcipo753/secant-dimensions-nonmaximal-isotropic-orthogonal-grassmannians) · [Manuscript source](main.tex) · [Exact verifier](verify.py)

**v1.0.1** credits the ordinary Grassmannian and stationarity arguments, determines the ideals and singular loci of the six exceptional secants, sharpens the odd-dimensional insertion estimate and avoids a duplicate check in `decide`. The classification is unchanged.

## Result

The manuscript determines every secant dimension in the Plücker embedding for complex totally isotropic vector $k$-planes with $k\ge 3$ and $N\ge 2k+2$. The form is nondegenerate, symmetric for $s=0$ and alternating for $s=1$, with $N$ even in the alternating case. The projective dimension at order $r\ge 1$ is

$$
\min\left\{r\left(1+k(N-k)-\binom{k+1}{2}+sk\right),\ \binom Nk-s\binom N{k-2}\right\}-1
$$

minus the defect in the table. Every unlisted defect is zero. In particular every non-maximal symplectic Grassmannian in this range is nondefective. The orthogonal family includes the even flag $\mathrm{OG}(n-1,2n)$ of Plücker weight $\omega_{n-1}+\omega_n$.

| Variety | Order | Expected | Actual | Defect |
| --- | ---: | ---: | ---: | ---: |
| $\mathrm{OG}(3,8)$ | 5 | 49 | 46 | 3 |
| $\mathrm{OG}(3,8)$ | 6 | 55 | 51 | 4 |
| $\mathrm{OG}(3,8)$ | 7 | 55 | 54 | 1 |
| $\mathrm{OG}(3,9)$ | 7 | 83 | 82 | 1 |
| $\mathrm{OG}(4,10)$ | 14 | 209 | 205 | 4 |
| $\mathrm{OG}(4,10)$ | 15 | 209 | 208 | 1 |

Corollary 3.2 gives generators of the six homogeneous ideals by Clifford minors in even dimension and a Pfaffian in dimension nine. All six affine cones are normal and Cohen–Macaulay, with singular locus given by a further drop in Clifford rank. The three hypersurfaces have reduced equations of degrees 8, 8 and 16, respectively, on the three varieties in table order. The middle equation is a Pfaffian.

Maximal isotropic Grassmannians, the odd maximal orthogonal Plücker embedding of weight $2\omega_n$, ordinary Grassmannians and $k=1,2$ are outside the theorem.

## Reproducing the finite verification

From the directory containing `verify.py`, run

```sh
OMP_NUM_THREADS=1 python3 -I -B -W error verify.py
```

The full 318-configuration replay takes about 45 minutes on the reference Mac. Runtime depends on the processor and BLAS implementation. The verifier needs Python 3.9 or later, NumPy available in isolated mode, a C11 compiler and a full-precision CPU CBLAS implementation providing `cblas_sgemm`. Assertions must be enabled. The calculation requires no network access or TeX installation.

On macOS the verifier links Accelerate. It supports Zig with the macOS command-line SDK or the system C compiler. The reference run used Zig 0.13.0. On other systems the compiler must be able to link CBLAS through `-lblas`. The script builds its embedded C code in a temporary directory and runs two matrix jobs with one BLAS thread each.

## What is checked

- The small tests compute the exceptional tangent ranks and the two even-dimensional Clifford normal-map ranks modulo 127. They also check the cubic residues and tensor ranks. For the extension step in Section 4, `square_rectangles()` tests the six square matrices with $d,d,9$ centers in free-factor order, separately from the auxiliary spanning tests.
- The registry contains 318 configurations, 72,251 finest characters and 39,943,981 total row dimensions. It includes 299 ordinary or quotient configurations and 19 mixed quartic configurations. A complete run reconstructs the columns and verifies the required pivots. The small tests are separate from these totals.
- The integer sweep covers 668,205 higher-degree finite formats. A format specifies the form type, ambient dimension and plane dimension. Both critical orders must pass. When $t$ divides $D$, there is one distinct critical order, and `decide` calls `branches` once. The sweep uses 169 direct or exceptional formats, 667,728 formats handled by the ordinary hyperplane cuts and 308 requiring the additional quartic procedure.

A successful full run ends with

```text
Exact configurations 318 finest characters 72251 total dimensions 39943981
Higher-degree finite formats 668205 by matrices/exceptions, ordinary cuts, cluster cuts [169, 667728, 308]
REMAINING_OPEN_FORMATS = 0
```

The manuscript proves that nonzero modular minors lift to characteristic zero. The claims on ideals, normality and singular loci are proved in the text using the Clifford pairing, the geometry of rank strata and the classical Cohen–Macaulay theorem for generic determinantal rings. The text also supplies the Clifford upper bounds, the geometric specialization and projection arguments, the simultaneous rank conditions on shared parameters, and the estimates for the infinite ranges. A failed pivot search gives no upper bound. The final zero counts uncovered formats in the stated finite sweep.

## Citation and license

The citation metadata are in [CITATION.cff](CITATION.cff). The manuscript and accompanying verification materials are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
