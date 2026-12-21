# Third-Party Notices

`sidereon` is licensed under the MIT License (see `LICENSE`). The Python
extension statically links the `sidereon`, `sidereon-core`, and
`trust-region-least-squares` Rust crates at engine revision
`fbb7ffc5ea30b92f75053e7d779f8ed791d51e69`. It contains, ports, or implements
code and data from the third-party sources below under each source's own terms,
including permissive open-source licenses, the IERS Conventions Software License
(which requires source-code inclusion, routine renaming, and derived-work
descriptions), and the NASA/JPL NAIF SPICE rules.

No copyleft code is included in this package. At runtime, the Python dependency
`httpx` depends on `certifi` (MPL-2.0), which is a dependency of a dependency
and is not included code.

--------------------------------------------------------------------------------
## Orekit 13.1.10 and Hipparchus 4.0.3 (Apache License 2.0)

The IERS 2010 Earth-orientation module in `sidereon-core` includes Orekit's
IERS coefficient tables and nutation arguments. Its date, rotation, and
interpolation code includes adaptations of the following Apache-2.0 sources:

- `AbsoluteDate.java`, `DateComponents.java`, `TimeComponents.java`,
  `UTCScale.java`, `UTCTAIOffset.java`, `UT1Scale.java`, `CIRFProvider.java`,
  `TIRFProvider.java`, `ITRFProvider.java`, `Transform.java`,
  `EOPHistory.java`, `IERSConventions.java`, `FundamentalNutationArguments.java`,
  `NutationCodec.java`, `PoissonSeries.java`, `PoissonSeriesParser.java`,
  `PolynomialParser.java`, `PolynomialNutation.java`, `SeriesTerm.java`,
  `TideTerm.java`, `LuniSolarTerm.java`, `PlanetaryTerm.java`,
  `GeneralTerm.java`, and `NoFarPlanetsTerm.java`. Copyright 2002-2025 CS GROUP.
- `TimeOffset.java`. Copyright 2022-2025 Luc Maisonobe.
- `KinematicTransform.java`. Copyright 2022-2025 Romain Serra.
- `Rotation.java`, `Vector3D.java`, `HermiteInterpolator.java`, `FastMath.java`,
  and `MathArrays.java`. Licensed to the Apache Software Foundation (ASF) under
  one or more contributor license agreements. Their headers refer to the
  Hipparchus NOTICE for copyright ownership and identify the modifications by
  the Hipparchus project.

The JPL DE binary reader in `sidereon-core` also includes adaptations of these
Orekit sources:

- `JPLEphemeridesLoader.java`, `PosVelChebyshev.java`, `JPLCelestialBody.java`,
  `Frame.java`, `TimeScale.java`, `TDBScale.java`, and `TCBScale.java`.
  Copyright 2002-2025 CS GROUP.
- `JPLInertialTransformProvider.java`. Copyright 2002-2026 CS Group.

The analytic zonal propagators use the Eckstein-Hechler and Brouwer-Lyddane
models and orbital element calculations from Orekit, copyright 2002-2025
CS GROUP, with elementary functions and derivative arithmetic from Hipparchus
under the same Apache License.

The GNSS attitude module includes Orekit's `GNSSAttitudeContext`, turn
providers, and `TurnSpan` (Copyright 2002-2025 CS GROUP), and Hipparchus'
`BracketingNthOrderBrentSolver`, `UnivariateSolverUtils`,
`UnivariateDerivative2`, and `FieldVector3D` under the licenses above.

The conjunction module includes adaptations of Orekit's `DefaultEncounterLOF`,
`ShortTermEncounter2DDefinition`, `StateCovariance`, and `Alfano2005`, and
Hipparchus' symmetric eigensolver, error function, and FastMath tables, under
the Apache License above.

The full license and NOTICE files are packaged at
`third_party_licenses/APACHE-2.0.txt`, `third_party_licenses/OREKIT-NOTICE.txt`,
and `third_party_licenses/HIPPARCHUS-NOTICE.txt`.

--------------------------------------------------------------------------------
## RTKLIB (BSD 2-Clause)

The integer least-squares (MLAMBDA/LAMBDA) solver (`lambda.c`), PPP measurement
update, broadcast ephemeris evaluators (`ephemeris.c`: `eph2pos`, `eph2clk`,
`geph2pos`, `geph2clk`, `seph2pos`, `deq`, `glorbit`, `seleph`, `selgeph`,
`selseph`, `satexclude`, `uniqnav`), and the RTKLIB geometry, precise
ephemeris, single-frequency SPP, and HARDISP routines in `sidereon-core` port
or follow RTKLIB. The full license text is packaged at
`third_party_licenses/RTKLIB-LICENSE.txt`.

  Copyright (c) 2007-2020, T. Takasu, All rights reserved.

  Redistribution and use in source and binary forms, with or without
  modification, are permitted provided that the following conditions are met:

  1. Redistributions of source code must retain the above copyright notice,
     this list of conditions and the following disclaimer.
  2. Redistributions in binary form must reproduce the above copyright notice,
     this list of conditions and the following disclaimer in the documentation
     and/or other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
  AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED. IN NO EVENT SHALL THE
  COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
  LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
  PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
  LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
  NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
  EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

--------------------------------------------------------------------------------
## ERFA (BSD 3-Clause)

Precession/nutation conventions and coefficient tables in `sidereon-core` are
derived from ERFA (Essential Routines for Fundamental Astronomy), itself
derived from IAU SOFA. The full ERFA license, including its SOFA heritage
terms, is packaged at `third_party_licenses/ERFA-LICENSE.txt`.

  Copyright (C) 2013-2023, NumFOCUS Foundation. All rights reserved.
  Licensed under the BSD 3-Clause License.

--------------------------------------------------------------------------------
## SciPy (BSD 3-Clause), Cephes, and Boost Math (Boost Software License 1.0)

The trust-region least-squares solver (`trust-region-least-squares`) contains
Rust ports of corresponding SciPy least-squares routines. In `sidereon-core`,
the Cephes inverse-gamma and normal functions and Brent's root solver are
covered by the SciPy license (`third_party_licenses/SCIPY-LICENSE.txt`).
Cephes Math Library copyright 1984-1995 Stephen L. Moshier. Brent's solver is
credited to Charles Harris.

The inverse-gamma seed and Lanczos coefficients include Boost Math material,
copyright John Maddock 2006, under the Boost Software License, Version 1.0,
packaged at `third_party_licenses/BOOST-LICENSE.txt`.

  Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
  All rights reserved.
  Licensed under the BSD 3-Clause License.

--------------------------------------------------------------------------------
## Reference BLAS and LAPACK 3.12.1 (Modified BSD 3-Clause)

`trust-region-least-squares/src/netlib.rs` ports the Reference BLAS and LAPACK
3.12.1 thin-SVD (`DGESDD`) and BLAS routines used by trust-region least
squares, and `sidereon-core/src/astro/math/netlib.rs` (with its `lstsq` and
`small_matrix` submodules) ports 3-vector `DDOT`, unblocked Householder QR
(`DGEQR2`, `DLARFG`, `DLARF1F`), small-system least squares (`DGELSD` /
`DLALSD`), and small-matrix linear solve, inverse, and 2x2 symmetric
eigensolver routines (`DGESV`, `DGETRF2`, `DGETRS`, `DLASWP`, `DTRSM`,
`DLAEV2`). The full license text is packaged at
`third_party_licenses/NETLIB-LICENSE.txt`.

  Copyright (c) 1992-2025 The University of Tennessee and The University
                          of Tennessee Research Foundation.  All rights
                          reserved.
  Copyright (c) 2000-2025 The University of California Berkeley. All
                          rights reserved.
  Copyright (c) 2006-2025 The University of Colorado Denver.  All rights
                          reserved.
  Licensed under the Modified BSD 3-Clause License.

--------------------------------------------------------------------------------
## GeographicLib 2.2 (MIT)

`sidereon-core/src/geodesic.rs` and `sidereon-core/src/geodesic/polygon.rs`
port the ellipsoid geodesic series, starting guesses, inverse solver, and
`PolygonArea` of GeographicLib 2.2 (`geodesic.c`). The full license text is
packaged at `third_party_licenses/GEOGRAPHICLIB-LICENSE.txt`.

  Copyright (c) 2012-2025, Charles Karney.
  Licensed under the MIT License.

--------------------------------------------------------------------------------
## IERS Conventions Software (IERS Conventions Software License)

The solid-earth, ocean, pole, and zonal Earth tide implementations in
`sidereon-core` derive from the IERS Conventions reference routines under the
IERS Conventions Software License (whose terms require distinct naming of the
derived work and modified routines, descriptions of differences, acknowledgment
in published works, and source-code distribution with the intact notice):

- `third_party_source/sidereon-core/tides/mod.rs` (`DEHANTTIDEINEL.F`, official
  source accessed 2026-07-20:
  <https://iers-conventions.obspm.fr/content/chapter7/software/dehanttideinel/DEHANTTIDEINEL.F>)
- `third_party_source/sidereon-core/tides/ocean.rs` (`ARG2.F`)
- `third_party_source/sidereon-core/tides/ocean_rtklib.rs` (`HARDISP.F`, via
  RTKLIB `tides.c`)
- `third_party_source/sidereon-core/igs_erp/zonal_tides.rs` (Chapter 8
  `RG_ZONT2.F` rev. 2011-12-20 and `FUNDARG.F` rev. 2010-02-25)
- `third_party_source/sidereon-core/rtk_filter/relpos_tide.rs`
  (`DEHANTTIDEINEL.F`, via RTKLIB demo5 `tides.c`)

Sidereon is independently named and is neither distributed by nor endorsed by
the IERS Conventions Center. The complete source files above at engine revision
`fbb7ffc5ea30b92f75053e7d779f8ed791d51e69` are included in wheels and source
distributions under `third_party_source/sidereon-core/`. The intact license
notice is packaged at `third_party_licenses/IERS-CONVENTIONS-SOFTWARE-LICENSE.txt`
and reproduced below:

  Copyright (C) 2008
  IERS Conventions Center

  ==================================
  IERS Conventions Software License
  ==================================

  NOTICE TO USER:

  BY USING THIS SOFTWARE YOU ACCEPT THE FOLLOWING TERMS AND CONDITIONS
  WHICH APPLY TO ITS USE.

  1. The Software is provided by the IERS Conventions Center ("the
     Center").

  2. Permission is granted to anyone to use the Software for any
     purpose, including commercial applications, free of charge,
     subject to the conditions and restrictions listed below.

  3. You (the user) may adapt the Software and its algorithms for your
     own purposes and you may distribute the resulting "derived work"
     to others, provided that the derived work complies with the
     following requirements:

     a) Your work shall be clearly identified so that it cannot be
        mistaken for IERS Conventions software and that it has been
        neither distributed by nor endorsed by the Center.

     b) Your work (including source code) must contain descriptions of
        how the derived work is based upon and/or differs from the
        original Software.

     c) The name(s) of all modified routine(s) that you distribute
        shall be changed.

     d) The origin of the IERS Conventions components of your derived
        work must not be misrepresented; you must not claim that you
        wrote the original Software.

     e) The source code must be included for all routine(s) that you
        distribute. This notice must be reproduced intact in any
        source distribution.

  4. In any published work produced by the user and which includes
     results achieved by using the Software, you shall acknowledge
     that the Software was used in obtaining those results.

  5. The Software is provided to the user "as is" and the Center makes
     no warranty as to its use or performance. The Center does not
     and cannot warrant the performance or results which the user may
     obtain by using the Software. The Center makes no warranties,
     express or implied, as to non-infringement of third party rights,
     merchantability, or fitness for any particular purpose. In no
     event will the Center be liable to the user for any consequential,
     incidental, or special damages, including any lost profits or lost
     savings, even if a Center representative has been advised of such
     damages, or for any claim by any third party.

  Correspondence concerning IERS Conventions software should be
  addressed as follows:

  Gerard Petit
  Internet email: gpetit[at]bipm.org
  Postal address: IERS Conventions Center
                  Time, frequency and gravimetry section, BIPM
                  Pavillon de Breteuil
                  92312 Sevres FRANCE

  or

  Brian Luzum
  Internet email: brian.luzum[at]usno.navy.mil
  Postal address: IERS Conventions Center
                  Earth Orientation Department
                  3450 Massachusetts Ave, NW
                  Washington, DC 20392

--------------------------------------------------------------------------------
## NAIF CSPICE N0067 (NASA/JPL SPICE Rules)

`sidereon-core/src/astro/spk.rs`, `sidereon-core/src/astro/spk/`, and
`sidereon-core/src/astro/body_frames/` follow the algorithms, arithmetic order,
and constants of NAIF CSPICE N0067 (SPK/DAF segment lookup and evaluators, NAIF
inertial frames, IAU WGCCRE 2015 / `pck00011.tpc` orientation models, binary
PCK types 2, 3, and 20, lunar PA/ME frames, ellipsoid and surface geometry, and
SPICELIB rotation/vector helpers).

SPICE is implemented and maintained by the California Institute of Technology /
Jet Propulsion Laboratory (JPL) under contract to NASA and sponsored by NASA's
Planetary Science Division. Per the NAIF Rules Regarding Use of SPICE
(<https://naif.jpl.nasa.gov/naif/rules.html>, JPL Clearance CL#05-2438): SPICE
components are publicly available without fee or licensing for non-commercial
and commercial use (TSPA export designation); redistribution of the unmodified
SPICE Toolkit requires prior written clearance from the NAIF manager, while
derived third-party SPICE-based software is permitted without NAIF support;
modifications must be noted; and acknowledgement of NASA's SPICE system is
encouraged. This Sidereon implementation is not supported or endorsed by NAIF,
JPL, Caltech, or NASA.

  THIS SOFTWARE AND ANY RELATED MATERIALS WERE CREATED BY THE CALIFORNIA
  INSTITUTE OF TECHNOLOGY (CALTECH) UNDER A U.S. GOVERNMENT CONTRACT WITH THE
  NATIONAL AERONAUTICS AND SPACE ADMINISTRATION (NASA). THE SOFTWARE IS
  TECHNOLOGY AND SOFTWARE PUBLICLY AVAILABLE UNDER U.S. EXPORT LAWS AND IS
  PROVIDED "AS-IS" TO THE RECIPIENT WITHOUT WARRANTY OF ANY KIND, INCLUDING ANY
  WARRANTIES OF PERFORMANCE OR MERCHANTABILITY OR FITNESS FOR A PARTICULAR USE
  OR PURPOSE (AS SET FORTH IN UNITED STATES UCC§2312-§2313) OR FOR ANY PURPOSE
  WHATSOEVER, FOR THE SOFTWARE AND RELATED MATERIALS, HOWEVER USED.

  IN NO EVENT SHALL CALTECH, ITS JET PROPULSION LABORATORY, OR NASA BE LIABLE
  FOR ANY DAMAGES AND/OR COSTS, INCLUDING, BUT NOT LIMITED TO, INCIDENTAL OR
  CONSEQUENTIAL DAMAGES OF ANY KIND, INCLUDING ECONOMIC DAMAGE OR INJURY TO
  PROPERTY AND LOST PROFITS, REGARDLESS OF WHETHER CALTECH, JPL, OR NASA BE
  ADVISED, HAVE REASON TO KNOW, OR, IN FACT, SHALL KNOW OF THE POSSIBILITY.

  RECIPIENT BEARS ALL RISK RELATING TO QUALITY AND PERFORMANCE OF THE SOFTWARE
  AND ANY RELATED MATERIALS, AND AGREES TO INDEMNIFY CALTECH AND NASA FOR ALL
  THIRD-PARTY CLAIMS RESULTING FROM THE ACTIONS OF RECIPIENT IN THE USE OF THE
  SOFTWARE

--------------------------------------------------------------------------------
## f2c / libf2c (AT&T / Lucent Technologies / Bellcore Permission Notice)

`sidereon-core/src/astro/body_frames/spice_math.rs` (`d_mod`, `pow_di`) and
`sidereon-core/src/astro/spk/propagation.rs` (`d_mod`) port the corresponding
`f2c` / `libf2c` Fortran runtime helpers used by CSPICE.

  Copyright 1990 - 1997 by AT&T, Lucent Technologies and Bellcore.

  Permission to use, copy, modify, and distribute this software
  and its documentation for any purpose and without fee is hereby
  granted, provided that the above copyright notice appear in all
  copies and that both that the copyright notice and this
  permission notice and warranty disclaimer appear in supporting
  documentation, and that the names of AT&T, Bell Laboratories,
  Lucent or Bellcore or any of their entities not be used in
  advertising or publicity pertaining to distribution of the
  software without specific, written prior permission.

  AT&T, Lucent and Bellcore disclaim all warranties with regard to
  this software, including all implied warranties of
  merchantability and fitness.  In no event shall AT&T, Lucent or
  Bellcore be liable for any special, indirect or consequential
  damages or any damages whatsoever resulting from loss of use,
  data or profits, whether in an action of contract, negligence or
  other tortious action, arising out of or in connection with the
  use or performance of this software.

--------------------------------------------------------------------------------
## python-sgp4 (MIT) and Vallado / CelesTrak SGP4

`sidereon-core/src/astro/sgp4/` and `sidereon-core/src/astro/tle.rs` port David
Vallado's SGP4 C++ reference implementation distributed through CelesTrak and
wrapped by `python-sgp4` (<https://github.com/brandon-rhodes/python-sgp4>).

Reference citation requested by `python-sgp4` and CelesTrak:

  Vallado, David A., Paul Crawford, Richard Hujsak, and T.S. Kelso,
  "Revisiting Spacetrack Report #3," presented at the AIAA/AAS
  Astrodynamics Specialist Conference, Keystone, CO, 2006 August 21-24,
  AIAA 2006-6753 (<https://celestrak.org/publications/AIAA/2006-6753/>,
  <https://celestrak.org/software/vallado-sw.php>).

  The MIT License (MIT)
  Copyright © 2012-2016 Brandon Rhodes

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in
  all copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.

--------------------------------------------------------------------------------
## FDLIBM (Sun Microsystems Permission Notice)

`sidereon-core/src/astro/math/fdlibm.rs` ports the FDLIBM sine, cosine, and
binary64 Payne-Hanek argument-reduction routines (`e_rem_pio2`, `k_rem_pio2`,
`k_sin`, `k_cos`).

  Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.

  Developed at SunSoft, a Sun Microsystems, Inc. business.
  Permission to use, copy, modify, and distribute this
  software is freely granted, provided that this notice
  is preserved.

--------------------------------------------------------------------------------
## Galileo NeQuick-G Data Tables

`sidereon-core/src/ionex/nequick_g_data.rs` contains the MODIP
(`modipNeQG_wrapped.txt`) and monthly CCIR (`ccir11.txt`-`ccir22.txt`) tables
converted from Annex C of European Commission, *European GNSS (Galileo) Open
Service: Ionospheric Correction Algorithm for Galileo Single Frequency Users*,
Issue 1.2, September 2016
(<https://www.gsc-europa.eu/sites/default/files/sites/all/files/Galileo_Ionospheric_Model.pdf>).

Source acknowledgement per European GNSS Service Centre Terms of Use
(<https://www.gsc-europa.eu/terms-of-use#copyright>, authorising downloading,
reproduction and use of all materials and documents published on the Website
with source acknowledgement): © EU 2011-2026. Document copyright
© European Commission, 2016, subject to Terms of Use and Disclaimers (p. i).

--------------------------------------------------------------------------------
## EGM96 Geoid Undulation Grid (Public Domain)

`sidereon-core/src/egm96_geoid_1deg.bin` embeds the Earth Gravitational Model
1996 (a joint NIMA/NGA, NASA GSFC, and Ohio State University model) 15-arcminute
grid (`WW15MGH.DAC`) decimated to a 1-degree lattice. As a work of the U.S.
Government it is in the public domain and is distributed by NGA without
restriction.

--------------------------------------------------------------------------------
## ncompress (Unlicense)

Historical Unix-compress (`.Z`) transport decoding uses the `ncompress` Python
package. It is free and unencumbered software released into the public domain
under the Unlicense. See <https://github.com/valgur/ncompress>.

--------------------------------------------------------------------------------
## newtua-lzw-z (MIT OR Apache-2.0)

The zero-output structural validator for historical Unix `compress` (`.Z`)
archives is derived from the `newtua-lzw-z` 0.1.0 decoder core. It follows LZW
code widths, CLEAR resets, and ncompress group alignment without decoding the
payload.

This derived code is used under the MIT license option:

  MIT License

  Copyright (c) 2026 Aleksei Trankov

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.

--------------------------------------------------------------------------------
## Compiled Rust Dependencies (Apache-2.0 and ISC)

The Python extension's compiled Rust dependency graph includes the following
Apache-2.0 components:

- `approx` 0.5.1, Copyright 2015 Brendan Zabarauskas;
- `nalgebra` 0.33.3, Copyright 2020 Sébastien Crozet;
- `nalgebra-macros` 0.2.2, by Andreas Longva and Sébastien Crozet; and
- `simba` 0.9.1, Copyright 2020 Sébastien Crozet.

The full Apache License, Version 2.0 text applying to those components (and to
Orekit and Hipparchus above) is packaged at `third_party_licenses/APACHE-2.0.txt`.

`libloading` 0.8.9 is included under the following ISC license:

  Copyright © 2015, Simonas Kazlauskas

  Permission to use, copy, modify, and/or distribute this software for any
  purpose with or without fee is hereby granted, provided that the above
  copyright notice and this permission notice appear in all copies.

  THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
  WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
  MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY
  SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
  WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION
  OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN
  CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

--------------------------------------------------------------------------------
## Reference Algorithms (No Code Copied)

The following informed implementations from published specifications and
literature; no source code was copied:

- Frame and time-scale conventions cross-checked against Skyfield (MIT) and IAU
  conventions.
- Galileo NeQuick-G algorithm: implemented from European Commission, *European
  GNSS (Galileo) Open Service: Ionospheric Correction Algorithm for Galileo
  Single Frequency Users*, Issue 1.2, September 2016 (embedded MODIP and CCIR
  tables acknowledged above under `© EU 2011-2026`).
- NRLMSISE-00: U.S. Naval Research Laboratory (public domain; Picone et al.,
  *J. Geophys. Res.*, 2002; Hedin, *J. Geophys. Res.*, 1987).
