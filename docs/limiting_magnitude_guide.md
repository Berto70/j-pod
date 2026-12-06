---
title: "Understanding Image Limiting Magnitude"
subtitle: "A beginner's guide to CCD images, photometry, and the J-POD implementation"
date: "6 December 2026"
toc-title: "Contents"
---

\newpage

# How to use this guide {.unnumbered}

This guide explains how an astronomical image can be assigned a limiting
magnitude, how J-POD (version 0.6.0) obtains one, and what must be verified
before that value can be considered robust across many images.
It is intended as a reference: terms are introduced before they are used, and
the current implementation is distinguished from future work.

The short version is:

> A limiting magnitude is not a property written into an image by nature. It
> is an estimate based on a stated filter, calibration, noise model, aperture,
> and detection threshold.

J-POD selects the limiting magnitude of an image in this order:

1. a limiting magnitude written in the FITS header (`MAGLIM`), as provided
   for J-VAR images (a 5σ point-source depth in a 3″ aperture in rSDSS);
2. for images identified as V band, an **image-wide, point-source estimate
   using sky Poisson noise only**, in a 3″-diameter aperture at a default
   threshold of SNR = 5;
3. the user-supplied `--vlim` value (default 21.5).

The automatic estimate is an initial model, not yet a validated measurement
of completeness. Results should be treated cautiously until image units,
zero-point and aperture conventions, calibration scatter, and detection
performance have been checked.

## Status labels used here {.unnumbered}

- **Implemented** means the behavior exists in the current J-POD source.
- **Needs verification** means code exists, but an assumption or accuracy has
  not yet been established across different data sets.
- **Planned** means it is a recommended next development step, not current
  behavior.

\newpage

# The basic idea

Astronomers often express the brightness of a source using a **magnitude**.
Magnitudes run in the opposite direction from everyday brightness numbers:
smaller magnitude means brighter light. A difference of five magnitudes means
a factor of 100 in brightness; one magnitude is a factor of about 2.512.

An image's **limiting magnitude**, written here as \(V_{\rm lim}\) for the V
filter, is the approximate magnitude of the faintest point-like source that
the image could detect under a specified rule. For example, an SNR-5 limit
means the limiting source is estimated to produce a signal five times the
estimated noise in the chosen measurement aperture.

This does not mean every source brighter than that value is guaranteed to be
found, or every fainter source is guaranteed to be missed. Real detection
depends on the detector, image processing, source shape, background, and
detection software. A calculated limit is best understood as a model-based
threshold; injection-and-recovery tests are a stronger way to measure actual
detection completeness.

## Why J-POD needs a limit

J-POD compares predicted asteroid magnitudes with an image's sensitivity. Its
magnitude probability is currently calculated as

\[
P_{\rm mag} =
\Phi\!\left(\frac{V_{\rm lim}-V_{\rm trailing}}{\sigma_V}\right),
\]

where:

- \(V_{\rm trailing}\) is the asteroid's predicted V magnitude adjusted for
  estimated trailing loss;
- \(V_{\rm lim}\) is the image-wide limit;
- \(\sigma_V\) is the adopted uncertainty in the asteroid magnitude; and
- \(\Phi\) is the cumulative distribution function of a normal distribution.

When the header provides `MAGLIM`, the comparison is made in that band
instead: \(V_{\rm lim}\) is replaced by `MAGLIM` and \(V_{\rm trailing}\) by
\(V_{\rm trailing} - 0.23\), i.e. a fixed asteroid colour \(r - V = -0.23\)
mag is assumed (see *Color indexes and asteroid comparisons*).

This gives one probability based on magnitude. J-POD also calculates a
positional probability and combines the two. At present, the limit is
treated as exact in this probability calculation. Uncertainty in the limit is
not yet propagated into \(P_{\rm mag}\).

# What is inside a CCD image?

## Light becomes charge, then numbers

A digital astronomical camera has light-sensitive detector elements called
**pixels**. A photon that is absorbed by the detector can release an electron.
The detector collects these electrons as electrical charge during an
exposure. Electronics then measure the charge and an analog-to-digital
converter turns the measurement into a number stored in the image.

The chain is approximately:

```text
photons -> detector electrons -> measured voltage/charge -> digital pixel value
```

The number in a FITS image is therefore not automatically a photon count or
an electron count. It may be a digital number, a calibrated electron value, a
rate, or a processed value. FITS headers sometimes describe the units, but
headers are not always complete or consistent.

## Electrons, ADU, DN, and gain

- **Electron (e-)**: a unit of detector charge. Photon arrival is statistical;
  for \(N\) detected photons/electrons, the Poisson standard deviation is
  approximately \(\sqrt{N}\) electrons.
- **ADU**: analog-to-digital unit, a digital number representing the detector
  measurement.
- **DN**: digital number. In many image files it is used much like ADU.
- **Gain**: a conversion factor between image units and electrons. A common
  definition is \(g = \mathrm{electrons}/\mathrm{ADU}\). A gain of
  \(0.83\ \mathrm{e^-}/\mathrm{ADU}\) means one ADU corresponds on average to
  0.83 collected electrons.
- **BUNIT**: a FITS header keyword that may state the units of pixel values.
  J-POD checks it and relevant unit-related header comments for integrated
  ADU/DN, integrated electrons, ADU/DN per second, or electrons per second.
  Generic “counts” is ambiguous because it does not identify ADU/DN versus
  electrons; conflicting explicit metadata is also treated as unknown. If
  explicit units are absent, comments on `PEDESTAL`, `CBLACK`, or `CWHITE`
  that specify ADU/DN can support an inference of integrated ADU/DN. Gain
  comments such as “e-/ADU” corroborate that inference but do not establish
  the image units by themselves. Explicit image-unit metadata takes
  precedence over these secondary clues. A plain ADU/DN or electron label is
  treated as integrated data; a rate must be explicitly marked per second.

If pixel values are in ADU, Poisson noise is not generally
\(\sqrt{\text{ADU}}\) unless the gain is exactly one electron per ADU. If
pixel values are in electrons, gain conversion is not needed for the
Poisson-noise calculation. If values are rates, the exposure-time conversion
must be handled differently.

## Other detector and image effects

These are common terms in CCD/CMOS imaging. They are **not all included** in
J-POD's current limiting-magnitude estimate.

- **Bias**: an electronic baseline added to avoid negative digitized values.
- **Dark current**: electrons produced by the detector even without incoming
  light. It generally increases with exposure time and temperature.
- **Read noise**: uncertainty added when the detector electronics read each
  pixel.
- **Flat field**: a correction for pixel-to-pixel sensitivity differences and
  illumination effects such as vignetting.
- **Stacking**: combining multiple exposures. Noise depends on how they were
  combined, rejected, rescaled, and weighted.
- **Saturation**: the detector or digitizer reaches its maximum representable
  value. Saturated stars cannot provide reliable flux measurements.

Images may already have had bias, dark, and flat corrections applied.
Reduction software may also rescale pixel values. Therefore, a FITS file
cannot always be interpreted from its pixel values alone; image provenance
and header documentation matter.

# Filters, bands, and magnitudes

## A filter selects colors of light

A filter passes some wavelengths and blocks others. Astronomers name
standardized wavelength ranges with band labels such as **B**, **V**, and
**R**. The V band is centered in visible light; R is redder. Other systems,
such as the Sloan survey, use labels such as \(g'\), \(r'\), and \(i'\).

The filter's full wavelength response is its **passband** or **transmission
curve**. A filter labelled `R` is not guaranteed to be identical to every
other filter labelled `R`: detector sensitivity, filter glass, optics, and
standard-system definitions can differ.

## A magnitude always belongs to a band and a system

A magnitude is measured through a passband. The same star can have different
values in V and R because its emitted light varies with wavelength. A catalog
value of \(V=15\) is not automatically an R magnitude of 15.

Magnitude systems also define how flux is referenced. Two common examples are
the Vega system and the AB system. A value in one system should not be mixed
with another without the appropriate convention or transformation.

## Color indexes and asteroid comparisons

A **color index** is a difference between magnitudes in two filters, for
example

\[
V-R.
\]

It describes how an object's measured brightness changes between those
bands. A redder object and a bluer object with the same R magnitude can have
different V magnitudes.

For an R-filter image, a defensible workflow would be:

1. Calibrate the image in its actual R-like passband using compatible
   reference-star magnitudes.
2. Compute the image's limit in that native passband, such as \(R_{\rm lim}\).
3. If comparison with asteroid V magnitudes is required, convert the one
   image-wide limit using an explicitly chosen representative asteroid color:
   \[
   V_{\rm lim} \approx R_{\rm lim} + (V-R)_{\rm assumed}.
   \]

The assumed color would be common to the image and the asteroid population
being studied, so the result remains one image-wide number. It is approximate:
individual asteroids have different colors.

J-POD implements the equivalent transformation on the asteroid side, and only
when the header provides `MAGLIM`: the predicted asteroid magnitude is
converted to the r band with a single representative color,

\[
r_{\rm asteroid} \approx V_{\rm trailing} + (r - V)_{\rm assumed},
\qquad (r - V)_{\rm assumed} = -0.23\ {\rm mag},
\]

and compared with `MAGLIM`. The value is cited in the code as Hoffmann et
al. (2024). Taxonomic color differences between asteroids (typically a
few tenths of a magnitude) are not modelled, and the filter of `MAGLIM` is
not checked: any `MAGLIM` is assumed to be an r-band depth.

## Current filter scope

**Implemented:** catalog-derived zero-point calibration is restricted to
images explicitly identified as V band because the local ASTAP V50 catalog is
being used for Johnson V magnitudes.

**Implemented:** for images whose header contains `MAGLIM` (J-VAR rSDSS
images prepared with `jpod/helpers/edit_jvar_header.py`), the header depth is
used directly, with the fixed asteroid color offset described above.

**Not implemented:** catalog calibration in R or Sloan bands, calibrated
filter transformations, or object-specific asteroid colors. Non-V images
without `MAGLIM` use the user-provided `--vlim` fallback. A header zero point
can still be read, but its filter and photometric convention are not
independently validated.

# Star images, FWHM, and apertures

## Why a star is a spot, not one pixel

Even a point-like star is recorded across multiple pixels. The telescope,
atmosphere, focus, tracking, and detector spread its light into a small image
called the **point-spread function (PSF)**. A star's apparent width can vary
across the image and between exposures.

## FWHM

**FWHM** means full width at half maximum. Imagine a cross-section through a
star's central peak. FWHM is the width of the star at the points where its
brightness has fallen to half the peak height. It is a width, not a radius.

J-POD estimates the widths of suitable stellar profiles and uses their robust
median. In the current measurement pass it seeks compact, relatively round,
bright profiles; excludes saturated and nearby blended candidates; and
examines at most the brightest 200 profile candidates. A FITS header FWHM
(for OAJ products, `OAJ PRO FWHMSEXT` in arcseconds, converted to pixels) is
preferred when it agrees with the measured value to within a factor of two;
otherwise J-POD reports a note and uses the image-measured value.

## Aperture and aperture flux

An **aperture** is a region around a source whose pixels are summed to
estimate its brightness. The **aperture flux** is the sum of the pixel values
inside that region after subtracting the estimated background. It is
measured in the image's pixel units. It is not the brightness of one pixel.

J-POD currently uses two different circular apertures:

- **Calibration aperture** (stellar fluxes and catalog zero point): radius
  equal to one FWHM. For FWHM \(=3.28\) pixels, this means radius \(3.28\)
  pixels, not diameter. The software sums discrete pixels whose centers fall
  inside the circle. For an ideal two-dimensional Gaussian PSF, a radius of
  one FWHM encloses \(1 - 2^{-4} \approx 93.8\%\) of the total light.
- **Limiting-magnitude aperture** (sky noise): diameter \(3''\), i.e. a
  continuous area

  \[
  A_{\rm pix} = \pi\left(\frac{1.5''}{s}\right)^{2},
  \]

  where \(s\) is the pixel scale in arcseconds per pixel. This matches the
  3″-aperture convention of the J-PLUS/J-VAR depths.

The zero point is tied to the aperture used to derive it, and no aperture
correction currently links the two apertures. For a Gaussian PSF and a
catalog-derived zero point, a source exactly at the computed \(V_{\rm lim}\)
has a 3″-aperture SNR equal to the nominal threshold multiplied by
\(f_{3''}/0.938\), where
\(f_{3''} = 1 - \exp[-4\ln 2\,(1.5''/\mathrm{FWHM})^2]\) is the light
fraction within 3″. The resulting offset of \(V_{\rm lim}\) is:

| FWHM | \(f_{3''}\) | Effective SNR / nominal | \(V_{\rm lim}\) offset |
|---|---|---|---|
| 1.0″ | 0.998 | 1.06 | 0.07 mag too bright |
| 1.5″ | 0.938 | 1.00 | none |
| 2.0″ | 0.790 | 0.84 | 0.19 mag too faint |
| 2.5″ | 0.631 | 0.67 | 0.43 mag too faint |
| 3.0″ | 0.500 | 0.53 | 0.68 mag too faint |

These values are idealized (Gaussian PSF, sky-limited noise) and indicate
the size of the effect, not a correction to apply. Header zero points carry
whatever aperture convention their producer used, which J-POD does not
check.

# Background and noise

## What is the background?

The image **background** is the broad level underneath sources. It can
include sky brightness (natural airglow, moonlight, light pollution, and
scattered light), detector offset, dark signal, and residuals from image
processing. Thus "measured image background" is not necessarily pure
astronomical sky.

Background and background noise are different:

- **Background level** is the average/typical pixel value underlying sources.
- **Noise** is the random variation around that level.

A bright, smooth sky can have a high background and correspondingly high
photon noise. A low background does not guarantee low noise if read noise or
processing artifacts are large.

## How J-POD estimates it

**Implemented:** J-POD uses Photutils `Background2D` with a 50-by-50-pixel
mesh and a median estimator to make a spatial background map. It subtracts
this map to find stars and estimate the residual scatter used by star
detection.

For the limiting-magnitude formula, J-POD takes the median of the background
map as the typical image-wide background per pixel and converts it to a rate
according to the pixel units (next section). The residual-noise estimate
used during star finding is **not** the \(\sigma_{\rm sky}\) in the
limiting-magnitude equation.

Using one median creates one image-wide limit. It does not describe local
changes due to vignetting, gradients, crowded fields, nebulosity, or a bright
Moon gradient.

## Sky Poisson noise

Photons arrive randomly. If the expected number of detected sky electrons is
\(N_e\), the Poisson standard deviation is approximately \(\sqrt{N_e}\)
electrons and the variance is \(N_e\) electrons squared.

Let:

- \(A_{\rm pix}\) be the area of the measurement aperture in pixels
  (\(\pi(1.5''/s)^2\) for the 3″ aperture);
- \(B\) be the median background per pixel in the units recorded by the
  image;
- \(t_{\rm exp}\) be exposure time in seconds; and
- \(q\) be electrons per native image unit: the gain in electrons/ADU for
  ADU/DN, or 1 for electron-valued pixels.

The background rate \(b\) is \(B/t_{\rm exp}\) for integrated images and \(B\)
for images already expressed per second. The variance of the sky-noise in an
aperture **flux rate**, in squared native-units-per-second, is

\[
\sigma_{\rm sky,rate}^{\,2}
=
\frac{A_{\rm pix}\,b}{q\,t_{\rm exp}}.
\]

Spelled out for the supported image types:

- integrated ADU/DN: \(\sigma_{\rm sky,rate}^{2}
  = A_{\rm pix}B/(g\,t_{\rm exp}^{2})\);
- integrated electrons: \(\sigma_{\rm sky,rate}^{2}
  = A_{\rm pix}B/t_{\rm exp}^{2}\);
- ADU/DN per second: \(\sigma_{\rm sky,rate}^{2}
  = A_{\rm pix}B/(g\,t_{\rm exp})\); and
- electrons per second: \(\sigma_{\rm sky,rate}^{2}
  = A_{\rm pix}B/t_{\rm exp}\).

The gain is applied only to ADU/DN data, and those data require a positive
`EGAIN` or `GAIN` card for an automatic limiting magnitude. The code does not
silently assume a gain of one if it is missing. For unknown or conflicting
units, automatic catalog calibration and \(V_{\rm lim}\) are disabled; the
pipeline continues with the user-provided `--vlim`.

## Noise not yet included

The current limit includes sky Poisson noise only. It does not include:

- read noise from reading the detector;
- dark-current shot noise;
- source Poisson noise at the detection threshold;
- uncertainty in estimating/subtracting the background;
- correlated noise introduced by resampling or stacking;
- cosmic rays, bad pixels, or other defects.

Moonlight is not a separate noise term in this first model; its smooth
contribution may raise the measured background, but gradients may make a
single median inadequate. The chosen omissions mean the current limit is an
approximation, not a complete detector noise model.

# Zero point: connecting image numbers to magnitudes

## What a zero point does

The image records flux in instrumental units, not standard magnitudes. A
**photometric zero point** is a calibration constant that relates measured
flux to a catalog magnitude.

J-POD uses a native-image-unit-per-second convention:

\[
m = ZP - 2.5\log_{10}(F/t_{\rm exp}),
\]

or equivalently

\[
ZP = m + 2.5\log_{10}(F/t_{\rm exp}),
\]

where \(F\) is the background-subtracted aperture flux. For integrated
images \(F/t_{\rm exp}\) is used; for rate images \(F\) is already a rate.
Thus, both cases produce a flux rate in the image's native unit per second.
Brighter sources have larger rates and smaller magnitudes.

This convention means the numerical zero point depends on the native image
unit and exposure-time convention. A zero point for ADU/s is not
automatically interchangeable with one for electrons/s. Catalog calibration
divides aperture flux by exposure time only when BUNIT says the image stores
integrated values. Header `ZP`, `MAGZERO`, and `PHOTZP` retain the existing
per-second-flux interpretation in the image's native unit; this assumption
still needs checking against each instrument's software documentation.

## Current zero-point procedure

For each image whose header does not contain `MAGLIM` and that at least one
NEA from the ephemeris dataset overlaps (images without one are not measured
at all), the current pipeline:

1. Loads pixels, WCS, exposure, filter, and selected header metadata.
2. Measures background, FWHM, candidate star profiles, and aperture fluxes
   in one shared image-analysis pass. If there are no suitable stars and no
   usable header FWHM, it preserves the background measurements and marks
   FWHM unavailable instead of stopping.
3. Checks numeric header zero points in order: `ZP`, `MAGZERO`, then
   `PHOTZP`. The first valid value wins. If the selected `ZP` or `MAGZERO`
   differs from a lower-priority value that is also present, the program
   warns and keeps the higher-priority value.
4. If there is no header zero point, only proceeds with catalog calibration
   if the filter is recognized as V and the local V50 catalog is available.
5. Selects nearby V50 sky-cell files, projects catalog coordinates into image
   pixels using the FITS WCS, and matches catalog stars to measured stars.
6. Requires at least five matches, uses at most the 50 brightest measured
   stars, rejects strong outliers with a median/MAD rule, and reports the
   median of individual zero-point estimates.

If a usable header zero point exists, the code returns it without opening the
catalog. The shared image-measurement pass has already run, however, because
background measurements are needed by the pipeline.

When FWHM cannot be measured and is also absent from the header, J-POD skips
the trailing-loss correction and catalog calibration. The output marks
`V_trailing`, the trail-to-FWHM ratio, and trailing loss as unavailable, and
the unadjusted asteroid \(V\) is used for magnitude probabilities. The
sky-noise limit itself does not depend on the FWHM, so it can still be
computed when a header zero point is available; otherwise `--vlim` is
used.

## What the J75 numbers mean

> **Note.** The numbers in this section were obtained on 9 November 2026 with
> an earlier configuration (aperture radius equal to the FWHM for the sky
> noise, SNR threshold 3, at most 100 profile candidates). They illustrate
> the calculation but are not the values produced by version 0.5.0, which
> uses a 3″-diameter aperture and SNR 5. They should be regenerated before
> being quoted.

The test image `data/J75_01_20110720204510.fits` has `FILTER='V'`,
`EXPTIME=90 s`, and no `BUNIT` card. Its `PEDESTAL` comment describes a
correction for zero-based ADU, and the `CBLACK` and `CWHITE` comments identify
their display levels as ADUs. The `EGAIN` and `GAIN` comments independently
give the electron-to-ADU/DN conversion. J-POD uses those ADU-specific cards
to infer integrated ADU/DN; the gain comments corroborate that inference.
Gain comments alone would not be enough. The FITS `BSCALE=1` and
`BZERO=32768` describe unsigned-integer storage encoding, not the physical
pixel units.

With the ADU-specific header clues now used, J-POD automatically derives the
catalog zero point and computes the sky-only limit. The current calculation
gives approximately:

- image-measured FWHM: \(3.28\) pixels (the header says 90 pixels, so the
  image-measured value is used);
- matched catalog stars: 7;
- median catalog-derived zero point: \(21.713\);
- robust scatter of individual star zero points: \(0.603\) mag;
- median background: \(2491.7\) image units/pixel for the exposure, or
  \(27.69\) image units/pixel/second;
- approximate aperture area (radius = FWHM, earlier configuration):
  \(\pi(3.28)^2 \approx 33.89\) pixels;
- sky noise in the aperture: about \(318.95\) image units, i.e.
  \(3.544\) image units per second (implying a gain of about
  \(0.83\ \mathrm{e^-/ADU}\)); and
- calculated sky-only limit at SNR 3: \(V_{\rm lim}=19.1469\), approximately
  \(19.15\) mag when rounded to two decimal places.

The calculation uses the integrated-ADU sky-noise formula and the recorded
gain. The header does not explicitly state a rate unit, so this inference
treats the values as integrated over the exposure. It is supported by
several related header comments, not by interpreting `BSCALE`/`BZERO` as
physical units.

The 0.603-mag scatter is a robust spread among the individual matched-star
zero-point estimates. It is **not yet a confidence interval or standard error
on \(V_{\rm lim}\)**. It is relatively large and makes this J75 estimate
provisional. More and better matches, a validated photometric aperture, and
understanding of the header/calibration conventions are needed before
relying on it for quantitative probabilities.

## Header zero points need validation

The current code accepts finite `ZP`, `MAGZERO`, and `PHOTZP` values without
independently establishing their filter, flux units, aperture convention, or
whether exposure time is already included. A header value can therefore be
numerically usable but physically incompatible with the image measurements.
Checking its plausibility against catalog stars is a useful future feature,
but that comparison must first ensure both values use the same filter and
flux convention.

# The current limiting-magnitude calculation

## Formula

With a 3″-diameter aperture and pixel scale \(s\) (arcsec/pixel),

\[
A_{\rm pix}=\pi\left(\frac{1.5''}{s}\right)^{2}.
\]

Let \(B\) be the median background per pixel, \(t_{\rm exp}\) the exposure
time, \(q\) the electrons per native image unit, and \(b\) the background
rate per pixel. For integrated images, \(b=B/t_{\rm exp}\); for rate images,
\(b=B\). The sky-noise standard deviation in **aperture flux rate** units is

\[
\sigma_{\rm sky,rate}
=
\sqrt{\frac{A_{\rm pix}\,b}{q\,t_{\rm exp}}}.
\]

The limiting magnitude at the selected SNR threshold is

\[
V_{\rm lim}
=
ZP - 2.5\log_{10}\!\left(
\mathrm{SNR}_{\rm threshold}\,
\sigma_{\rm sky,rate}
\right).
\]

Here \(ZP\) is calibrated for the native image unit per second, and
\(\sigma_{\rm sky,rate}\) has those same units. The code uses \(q=g\) for
ADU/DN and \(q=1\) for electrons. An ADU/DN image without a positive gain, or
an image whose units cannot be identified, cannot produce an automatic
limit.

## SNR threshold

**SNR** is signal-to-noise ratio: source signal divided by the uncertainty
in that signal measurement. The default threshold of the `j-pod` command is
5, consistent with the 5σ convention of the J-PLUS/J-VAR depths. It can be
changed with `--snr`, for example `--snr 3`. A higher threshold is more
conservative and produces a brighter (numerically smaller) limiting
magnitude. Changing the threshold from 5 to 3 makes the limit fainter by
\(2.5\log_{10}(5/3) \approx 0.55\) mag.

## How the limit is used

If the header contains `MAGLIM`, that value is used and no zero point or
sky-noise limit is computed. The image is still measured to obtain the FWHM
for the trailing loss, unless `--header-only` is given; then the pixels are
not read (except for `--savefig`) and the header FWHM is used without being
checked against the image. With `--header-only`, an image whose header lacks
the FWHM, `MAGLIM` or a zero point is skipped and listed in
`skipped_images.csv` instead.
Otherwise, for V-band images with an available
zero point, recognized image units, a usable background, and (for ADU/DN) a
valid gain, the calculated value replaces `--vlim` for the
detection-probability calculation and plots. If those conditions are not
met, J-POD reports why and falls back to the supplied `--vlim` value
(default 21.5). The limit used is printed in the terminal but not written to
the output table.

The calculation produces one global point-source limit using the median
background and a fixed 3″ aperture. Asteroid trails are handled
separately by the existing trailing-loss estimate, which adjusts predicted
asteroid magnitude before computing the magnitude probability. This does not
make the image limit a local map of sensitivity.

# What has been implemented, and what has not

## Implemented now

- FITS loading selects the science HDU (primary or image extension,
  including tile-compressed `.fz` files) and collects filter, exposure,
  `MAGLIM`, selected zero-point and FWHM keywords, saturation level, gain
  keywords, and BUNIT/unit-related comments.
- A header `MAGLIM` takes precedence over any computed limit and is compared
  with asteroid magnitudes shifted by the colour of the image's filter
  (`V_MINUS_FILTER`; rSDSS: \(r - V = -0.23\) mag). With `--header-only`,
  images are not read or measured; those whose header lacks the FWHM,
  `MAGLIM` or a zero point are skipped and listed in `skipped_images.csv`.
- Images that no NEA of the ephemeris dataset overlaps are not measured.
- Explicit integrated ADU/DN, integrated electrons, ADU/DN/s, and electrons/s
  image units are distinguished. Ambiguous or conflicting unit metadata does
  not trigger a guessed automatic limit.
- One shared image-analysis pass estimates a spatial background map, a robust
  residual scatter for star detection, stellar profiles, FWHM, and aperture
  fluxes.
- Header `ZP` is preferred to `MAGZERO`, which is preferred to `PHOTZP`; if
  none is present, V50 catalog matching is attempted only for recognized V
  filters.
- V50 lookup reads sky cells near measured stars rather than scanning the
  whole catalog.
- Catalog-derived calibration requires at least five matches and reports
  robust scatter.
- A sky-only V-band limit is calculated using the unit-aware background rate,
  a 3″-diameter aperture, gain for ADU/DN data, and a configurable SNR
  threshold (default 5).
- The automatic limit is passed into magnitude-probability calculations and
  plots; `--vlim` remains a fallback.

## Explicitly not implemented or not yet verified

- Recognition of rescaled/stacked products and images whose noise is
  correlated by processing.
- Validation of the new BUNIT/comment classification against many cameras and
  processing packages.
- Automatic limits for ADU/DN data when no positive gain is recorded.
- Validation that header zero points share the filter and rate/aperture
  convention used by the calculation.
- An aperture correction between the FWHM-radius calibration aperture and
  the 3″ limiting-magnitude aperture.
- Validation of `MAGLIM` (numerical type, filter) and of the adopted
  asteroid color offset; object-specific colors.
- Read-noise, dark-current, source-shot-noise, or resampling-noise terms.
- A spatial limiting-magnitude map or a validated typical/conservative
  image-wide background policy.
- Uncertainty propagation from FWHM, zero point, background, gain, or catalog
  magnitudes into a \(V_{\rm lim}\) interval.
- Propagation of limit uncertainty into a range or distribution for
  \(P_{\rm mag}\).
- Catalog calibration for non-V filters.
- Validation against measured detection completeness using artificial-source
  injection and recovery.

# Remaining work, in priority order

This is the recommended sequence for making the estimate robust across many
images. Earlier steps support the correctness of later ones.

## Priority 1 — Validate unit and gain interpretation

The code now reads `BUNIT` and relevant comments and recognizes integrated
ADU/DN, integrated electrons, ADU/DN rates, and electron rates. Next, verify
these classifications and gain conventions against representative camera
headers and processing software. Also check how stacked, rescaled, or
background-subtracted products should be handled; those remain unsupported or
ambiguous and should use the `--vlim` fallback until their noise properties
are known.

## Priority 2 — Verify the zero point and J75 calibration scatter

Inspect the individual matched stars and their positions, fluxes, magnitudes,
and per-star zero points. Investigate J75's 0.603-mag robust scatter. Check
match quality, saturation, blending, background subtraction, catalog
uncertainty, filter identity, and whether the aperture/zero-point convention
is valid. Define and validate the meanings of header zero-point keywords.

## Priority 3 — Define the image-wide background and aperture rule

Decide whether the limit means typical sensitivity, a conservative value, or
another chosen statistic. Test the median background against gradients,
vignetting, bright stars, bad pixels, crowded fields, and source-free areas.
Make the calibration and noise apertures consistent: either measure
calibration fluxes in the same 3″ aperture or derive an aperture correction
from the measured stars. Document the point-source assumption.

## Priority 4 — Propagate uncertainty into the limit and probability

Estimate uncertainty in FWHM, zero point, and background. Because FWHM sets
the calibration aperture (and, after Priority 3, possibly an aperture
correction), propagate these inputs together, for example by resampling the
calibration stars and stellar-profile measurements and recalculating
\(ZP\), \(\sigma_{\rm sky}\), and \(V_{\rm lim}\). For the `MAGLIM` path,
include the uncertainty of the adopted asteroid color. Use the resulting limit distribution to compute a
probability interval or distribution for \(P_{\rm mag}\). Keep asteroid
magnitude uncertainty separate from image-limit uncertainty, and state which
sources are included.

## Priority 5 — Add other noise sources

After the sky-only path is validated, add read noise, dark-current noise, and
source shot noise when the image metadata supports them. Account for
correlated noise in resampled/stacked data where relevant. These terms should
be added in variance space with compatible units, not by adding standard
deviations blindly.

## Priority 6 — Expand filter support

Identify the actual filter system, use compatible reference-star magnitudes,
and calibrate limits in the native band. The `MAGLIM` path already applies a
fixed asteroid color; its value and uncertainty should be validated against
asteroid photometry in the relevant surveys, the filter of `MAGLIM` should be
checked, and the color uncertainty should be included in \(\sigma\) for
\(P_{\rm mag}\). Do not silently treat R, Sloan \(r'\), and V as
interchangeable.

## Priority 7 — Validate performance on known and synthetic cases

Use synthetic images with known backgrounds, gain, FWHM, zero point, and
source fluxes. Test real images with trustworthy photometry. Check sensible
responses to changes in exposure, background, and seeing. Finally, inject
artificial sources and measure recovery rate versus magnitude; this tests
actual detection completeness rather than only the analytic noise threshold.

### Immediate next development task

The most useful next tasks are to **regenerate the J75 example with the
current configuration and resolve the aperture inconsistency (Priority 3)**,
then **validate the unit/gain rules and the J75 calibration (Priorities 1
and 2)**: confirm the stored pixel units and exposure convention, and inspect
why the seven matched J75 stars produced a large zero-point spread. Until
those checks are done, the automatic number is a useful experiment but not
a robust cross-instrument result.

# Glossary

**ADU (analog-to-digital unit)** — A digital value representing measured
detector charge or voltage. Often similar to DN.

**Airmass** — A measure of the amount of atmosphere along a line of sight.
Larger airmass generally means more extinction. A calibrated in-field
zero point already reflects the observed atmosphere for that exposure, so an
additional correction must not be applied without checking its convention.

**Aperture** — A selected region around a source whose pixel values are summed.

**Aperture flux** — Background-subtracted sum of image values in an aperture.

**Aperture correction** — Adjustment for light outside the chosen aperture
when converting aperture flux to a total-source flux convention.

**Astrometric catalog** — A catalog giving sky positions; it may or may not
also provide suitable photometric magnitudes.

**Background** — The image level underneath sources; it may combine sky,
detector, and processing contributions.

**Band / passband** — A wavelength range selected by a filter and its
detector/optical response, such as V or R.

**Bias** — Electronic offset added to detector measurements.

**CCD / CMOS** — Common solid-state detector technologies used in digital
cameras. Both convert incoming light into measurable charge.

**Color / color index** — Difference between magnitudes in different bands,
such as \(V-R\); describes how an object's brightness changes with wavelength.

**Dark current** — Detector-generated charge accumulated without incident
light.

**DN (digital number)** — A pixel's stored numerical value; often used
interchangeably with ADU.

**Exposure time (\(t_{\rm exp}\))** — Duration for which the detector
collected light.

**FITS** — Flexible Image Transport System, a standard astronomical file
format containing arrays and metadata headers.

**FWHM** — Full width at half maximum; a measure of a star's image width.

**Gain (\(g\))** — Conversion between image units and electrons, commonly
electrons per ADU.

**Limiting magnitude (\(V_{\rm lim}\))** — Estimated faintest source magnitude
detectable under a stated SNR and measurement procedure.

**MAGLIM** — FITS header card read by J-POD as a precomputed limiting
magnitude; for J-VAR images it holds the 5σ, 3″-aperture rSDSS depth.

**Magnitude** — Logarithmic brightness scale; a smaller value is brighter.
Magnitudes must be associated with a band and photometric system.

**MAD (median absolute deviation)** — Robust measure of spread around a
median. A scaled MAD is used in the code to reduce the influence of outliers.

**Photometry** — Measurement and calibration of source brightness.

**Photon shot noise / Poisson noise** — Random variation in photon arrivals;
for \(N\) counts the standard deviation is approximately \(\sqrt{N}\).

**PSF (point-spread function)** — Image shape produced by a point-like source
such as a distant star.

**Read noise** — Noise introduced by detector readout electronics.

**SNR (signal-to-noise ratio)** — Measured source signal divided by its
estimated uncertainty.

**Zero point (\(ZP\))** — Calibration constant relating instrumental
flux/rate to a standard magnitude for a specified filter and convention.

**WCS (World Coordinate System)** — FITS metadata mapping image pixels to sky
coordinates such as right ascension and declination.

# Further reading

These sources provide additional detail and define relevant data standards:

1. **J-POD implementation:** `jpod/image_geometry.py`,
   `jpod/image_analysis.py`, `jpod/photometric_calibration.py`,
   `jpod/detection.py`, `jpod/trailing_loss.py`, and
   `docs/pipeline_guide.md`.
2. **FITS Standard:** NASA/GSFC FITS Support Office,
   <https://fits.gsfc.nasa.gov/fits_standard.html>.
3. **Photutils background estimation:** Astropy Photutils documentation,
   <https://docs.astropy.org/projects/photutils/en/stable/user_guide/background.html>.
4. **ASTAP star databases:** ASTAP documentation and database downloads,
   <https://www.hnsky.org/astap.htm#index>.
5. **APASS multi-band photometry:** AAVSO APASS overview,
   <https://archive.aavso.org/apass>.
6. **Asteroid multi-band photometry:** NASA Planetary Data System Small
   Bodies Node, SDSS Moving Object Catalog,
   <https://sbn.psi.edu/pds/resource/sdssmoc.html>.
7. **Trailing loss:** Jones, R. L., et al. 2018, Icarus, 303, 181,
   <https://doi.org/10.1016/j.icarus.2017.11.033>.
8. **Asteroid band corrections:** Hoffmann et al. 2024, cited in
   `jpod/detection.py` for the \(r - V\) offset; presumably
   arXiv:2408.07474 (DePhOCUS), to be confirmed.

The code behavior described here was checked against J-POD version 0.5.0
(branch `dev_gb_nea`, commit `db5d200`) on 6 December 2026. External catalog products and documentation can change;
check their current release notes before relying on catalog details.
